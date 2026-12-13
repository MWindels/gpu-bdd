use cuda_device::warp::{redux_sync_and, redux_sync_or, match_any_sync, ballot_sync};
use cuda_device::debug::gpu_printf;

use super::binary_tree::{PackedElement, PACKED_ELEMENT_BITS, PackedBinaryHeap, BinaryHeap};
use super::expression::{Trit, MAX_PROP_TREE_SIZE, Payload, PropositionalTree};

const COFACTOR_NODE_BITS: usize = 2;
const COFACTOR_ELEMENTS: usize = MAX_PROP_TREE_SIZE.div_ceil(PACKED_ELEMENT_BITS / COFACTOR_NODE_BITS);

type CofactorArray = [PackedElement; COFACTOR_ELEMENTS];
type CofactorHeap = PackedBinaryHeap<COFACTOR_ELEMENTS, COFACTOR_NODE_BITS>;

/// Generates a `CofactorArray` initialized with a given default value.
macro_rules! cofactor_array {
    ($value:expr) => {
        [($value) as PackedElement; COFACTOR_ELEMENTS]
    };
}

/// Computes the result of repeating a `bits`-sized pattern across a packed element.
pub const fn repeating_bits(pattern: PackedElement, bits: usize) -> PackedElement {
    if bits <= PACKED_ELEMENT_BITS {
        // Note: Could a warning be better here?
        debug_assert!(PACKED_ELEMENT_BITS % bits == 0, "pattern does not evenly divide the element size");

        let mut element: PackedElement = 0;

        let mut offset = 0;
        while offset < PACKED_ELEMENT_BITS {
            element |= pattern << offset;
            offset += bits;
        }

        element
    } else {
        pattern
    }
}

/// Computes the result of repeating a one-byte pattern across a packed element.
pub const fn repeating_byte(pattern: u8) -> PackedElement {
    repeating_bits(pattern as PackedElement, 8)
}

/// Applies a unary operation to every element in array `a`.
/// The result overwrites `a`.
fn array_unary_op(op: impl Fn(PackedElement) -> PackedElement, a: &mut CofactorArray) {
    for i in 0..COFACTOR_ELEMENTS {
        a[i] = op(a[i]);
    }
}

/// Applies a binary operation to every pair of elements in arrays
/// `a` and `b`.  The result overwrites `a`.
fn array_binary_op(op: impl Fn(PackedElement, PackedElement) -> PackedElement, a: &mut CofactorArray, b: &CofactorArray) {
    for i in 0..COFACTOR_ELEMENTS {
        a[i] = op(a[i], b[i]);
    }
}

/// Negates the elements of `a`.
fn array_not(a: &mut CofactorArray) {
    array_unary_op(|a_i| -> PackedElement {!a_i}, a);
}

/// Writes the elements of `b` into `a`.
fn array_overwrite(a: &mut CofactorArray, b: &CofactorArray) {
    array_binary_op(|_, b_i| -> PackedElement {b_i}, a, b);
}

/// Applies in-place bitwise AND to every pair of elements in `a`
/// and `b` and returns the result by overwriting `a`.
fn array_and(a: &mut CofactorArray, b: &CofactorArray) {
    array_binary_op(|a_i, b_i| -> PackedElement {a_i & b_i}, a, b);
}

/// Applies in-place bitwise AND to every element in `a` with the
/// element `b` and returns the result by overwriting `a`.
fn array_and_repeating(a: &mut CofactorArray, b: PackedElement) {
    array_unary_op(|a_i| -> PackedElement {a_i & b}, a);
}

/// Applies in-place bitwise AND to every set of identical-index elements in
/// `a` and `a` equivalents across different threads in a device warp specified
/// by `thread_mask`.  The result is returned by overwriting `a`.
fn array_warp_and(a: &mut CofactorArray, thread_mask: u32) {
    array_unary_op(|a_i| -> PackedElement {redux_sync_and(thread_mask, a_i)}, a);
}

/// Applies in-place bitwise OR to every pair of elements in `a`
/// and `b` and returns the result by overwriting `a`.
fn array_or(a: &mut CofactorArray, b: &CofactorArray) {
    array_binary_op(|a_i, b_i| -> PackedElement {a_i | b_i}, a, b);
}

/// Applies in-place bitwise OR to every element in `a` with the
/// element `b` and returns the result by overwriting `a`.
fn array_or_repeating(a: &mut CofactorArray, b: PackedElement) {
    array_unary_op(|a_i| -> PackedElement {a_i | b}, a);
}

/// Applies in-place bitwise OR to every set of identical-index elements in
/// `a` and `a` equivalents across different threads in a device warp specified
/// by `thread_mask`.  The result is returned by overwriting `a`.
fn array_warp_or(a: &mut CofactorArray, thread_mask: u32) {
    array_unary_op(|a_i| -> PackedElement {redux_sync_or(thread_mask, a_i)}, a);
}

/// Applies in-place bitwise XOR to every pair of elements in `a`
/// and `b` and returns the result by overwriting `a`.
fn array_xor(a: &mut CofactorArray, b: &CofactorArray) {
    array_binary_op(|a_i, b_i| -> PackedElement {a_i ^ b_i}, a, b);
}

/// Applies in-place bitwise XOR to every element in `a` with the
/// element `b` and returns the result by overwriting `a`.
fn array_xor_repeating(a: &mut CofactorArray, b: PackedElement) {
    array_unary_op(|a_i| -> PackedElement {a_i ^ b}, a);
}

/// Returns constants relevant to bit shifting a whole array.  These
/// include (1) the number of elements the shift will remove, (2) the
/// number of extra bits the shift will remove after shifting the
/// elements, and (3) the number of elements the shift will retain.
const fn array_shift_constants(offset: usize) -> (usize, u32, usize) {
    // Note: The unbounded_sh* functions require a u32 rhs.
    let elems_to_shift: usize = offset / PACKED_ELEMENT_BITS;
    let bits_to_shift: u32 = (offset % PACKED_ELEMENT_BITS) as u32;

    (
        if elems_to_shift < COFACTOR_ELEMENTS {elems_to_shift} else {COFACTOR_ELEMENTS},
        bits_to_shift,
        COFACTOR_ELEMENTS.saturating_sub(elems_to_shift)
    )
}

/// Performs an in-place unbounded right shift on the elements of
/// an array, treating them as a single contiguous value.  The
/// result is returned by overwriting `a`.
fn array_down_shift(a: &mut CofactorArray, offset: usize) {
    let (elems_to_shift, bits_to_shift, remaining_elems) = array_shift_constants(offset);
    let remaining_bit_mask: PackedElement = (1 << bits_to_shift) - 1;

    if remaining_elems > 0 {
        a[0] = a[elems_to_shift].unbounded_shr(bits_to_shift);
    }

    for i in 1..remaining_elems {
        // The cast on PACKED_ELEMENT_BITS is truncating, but I don't expect it to ever be big enough for that to matter.
        a[i - 1] |= (a[elems_to_shift + i] & remaining_bit_mask).unbounded_shl((PACKED_ELEMENT_BITS as u32) - bits_to_shift);
        a[i] = a[elems_to_shift + i].unbounded_shr(bits_to_shift);
    }

    for i in remaining_elems..COFACTOR_ELEMENTS {
        a[i] = 0;
    }
}

/// Performs an in-place unbounded left shift on the elements of
/// an array, treating them as a single contiguous value.  The
/// result is returned by overwriting `a`.
fn array_up_shift(a: &mut CofactorArray, offset: usize) {
    let (elems_to_shift, bits_to_shift, remaining_elems) = array_shift_constants(offset);
    let remaining_bit_mask: PackedElement = !((!(0 as PackedElement)).unbounded_shr(bits_to_shift));

    if remaining_elems > 0 {
        a[COFACTOR_ELEMENTS - 1] = a[remaining_elems - 1].unbounded_shl(bits_to_shift);
    }

    for i in (elems_to_shift..(COFACTOR_ELEMENTS - 1)).rev() {
        // Truncating cast on PACKED_ELEMENT_BITS doesn't matter, see note in array_down_shift.
        a[i + 1] |= (a[i - elems_to_shift] & remaining_bit_mask).unbounded_shr((PACKED_ELEMENT_BITS as u32) - bits_to_shift);
        a[i] = a[i - elems_to_shift].unbounded_shl(bits_to_shift);
    }

    for i in 0..elems_to_shift {
        a[i] = 0;
    }
}

/// A type which represents a partially-resolved Boolean expression.
/// Conceptually, this is like a mask on a propositional tree.
pub struct Cofactor<'p> {
    prop_tree: &'p PropositionalTree,
    mask: CofactorHeap,
}

impl Cofactor<'_> {
    const NULL: PackedElement = 0b00;
    const UNKNOWN: PackedElement = 0b01;
    const FALSE: PackedElement = 0b10;
    const TRUE: PackedElement = 0b11;

    /// Creates a new cofactor of some propositional tree.
    pub fn new<'p>(prop_tree: &'p PropositionalTree) -> Cofactor<'p> {
        let mut new = Cofactor::<'p> {
            prop_tree,
            mask: CofactorHeap::new(),
        };

        new.fill_subtree(0);

        new
    }

    /// Returns a mask which governs participation in cofactor
    /// operations which take place at the warp level.
    fn thread_mask(participants: usize) -> u32 {
        assert!(participants <= 32, "no more than 32 cofactors can participate simultaneously");
        (((((1u64) << participants) - 1) << 1) | 1) as u32
    }

    /// Predicate which checks whether the given thread is active in
    /// the given thread mask.
    fn thread_active(thread_mask: u32, thread_id: u32) -> bool {
        thread_mask & (1u32 << thread_id) != 0
    }

    /// Returns the value of the node at `idx` as a trit.  If the
    /// node does not exist, None is returned instead.
    pub fn value(self: &Self, idx: usize) -> Option<Trit> {
        match self.mask.get(idx) {
            Self::UNKNOWN => Some(Trit::Unknown),
            Self::FALSE => Some(Trit::False),
            Self::TRUE => Some(Trit::True),
            _ => None,
        }
    }

    /// Extracts the high and low bits of each cofactor node.  The
    /// results are returned in two separate arrays.  The high bits
    /// are returned shifted down one position for easier comparison.
    fn high_low_bits(self: &Self) -> (CofactorArray, CofactorArray) {
        // Need two copies of the cofactor heap.
        let mut high_bits = self.mask.array.clone();
        let mut low_bits = self.mask.array.clone();

        // Extract the high bits of each cofactor node.
        array_and_repeating(&mut high_bits, repeating_byte(0xAA));
        array_down_shift(&mut high_bits, 1);

        // Extract the low bits of each cofactor node.
        array_and_repeating(&mut low_bits, repeating_byte(0x55));

        (high_bits, low_bits)
    }

    /// Computes a mask which covers cofactor nodes which are non-null.
    fn existential_mask(self: &Self) -> CofactorArray {
        // We're going to compare the high and low bits of the cofactor nodes.
        let (mut high_bits, mut low_bits) = self.high_low_bits();

        // Evaluate where either high or low bits are true and make a copy.
        array_or(&mut high_bits, &low_bits);
        array_overwrite(&mut low_bits, &high_bits);

        // Shift one copy up and join them together.
        array_up_shift(&mut high_bits, 1);
        array_or(&mut high_bits, &low_bits);

        // Since we wrote to high_bits, return it as the result.
        high_bits
    }

    /// Computes a mask which covers cofactor nodes which represent unknown values.
    fn unknown_mask(self: &Self) -> CofactorArray {
        // We need to compare the high and low bits of the cofactor nodes.
        let (mut high_bits, mut low_bits) = self.high_low_bits();

        // Check where the high bits are 0 and the low bits are 1, then duplicate.
        array_not(&mut high_bits);
        array_and(&mut high_bits, &low_bits);
        array_overwrite(&mut low_bits, &high_bits);

        // Shift one copy up and join them.
        array_up_shift(&mut high_bits, 1);
        array_or(&mut high_bits, &low_bits);

        // Return the array we wrote the mask to.
        high_bits
    }

    /// Computes a mask which covers cofactor nodes which represent a literal.
    fn literal_mask(self: &Self) -> CofactorArray {
        // Need one copy of the cofactor heap and a location for the upcoming low bits.
        let mut high_bits = self.mask.array.clone();
        let mut copy_bits: CofactorArray = cofactor_array!(0);

        // Extract the high bits of each cofactor node.
        array_and_repeating(&mut high_bits, repeating_byte(0xAA));

        // Copy the high bits and move them to the low position.
        array_overwrite(&mut copy_bits, &high_bits);
        array_down_shift(&mut copy_bits, 1);

        // Join the original high bits with the down-shifted copy.
        array_or(&mut high_bits, &copy_bits);

        // Return high_bits since it was last written to.
        high_bits
    }

    /// Removes all nodes from the sub-tree rooted at `idx` by zeroing them.
    /// Assumes that null nodes are represented with all zeros.
    fn clear_subtree(self: &mut Self, idx: usize) {
        let mut start_idx = idx;
        let mut level: u32 = 0;

        while self.mask.clear_range(start_idx, start_idx + (2usize).pow(level)) {
            match self.mask.left(start_idx) {
                Some(left_idx) => {
                    start_idx = left_idx;
                    level += 1;
                },
                None => break,
            }
        }
    }

    /// Adds nodes to the sub-tree rooted at `idx` based on what appears in the
    /// original propositional tree.
    fn fill_subtree(self: &mut Self, idx: usize) {
        // Note: We don't use a prop-tree iterator here because we may need to set nodes to null just past the leaves.
        // TODO: Assess whether it's worth having this function.  We don't really want overwrites to be possible.
        match self.prop_tree.payload(idx) {
            Payload::Null => {
                self.mask.set(idx, Self::NULL);
                return;
            },
            Payload::Literal(value) => {
                self.mask.set(idx, if self.prop_tree.negated(idx) ^ value {Self::TRUE} else {Self::FALSE});
            },
            _ => {
                self.mask.set(idx, Self::UNKNOWN);
            },
        }

        if let Some(left_idx) = self.mask.left(idx) {
            self.fill_subtree(left_idx);
        }
        if let Some(right_idx) = self.mask.right(idx) {
            self.fill_subtree(right_idx);
        }
    }

    /// Attempts to resolve the operator at `idx`.  Returns a Boolean to indicate
    /// whether or not the operator was resolvable.  This function sets the value
    /// of the operator if it was found to be resolvable and was previously unknown.
    /// This function does not clear the sub-trees of resolved nodes.  If the node at
    /// `idx` is not an operator, this function panics.
    fn resolve(self: &mut Self, idx: usize) -> bool {
        if let Some(value) = self.value(idx) {
            match value {
                Trit::False | Trit::True => {
                    true
                },
                Trit::Unknown => {
                    if let Some(left_idx) = self.mask.left(idx)
                    && let Some(left_value) = self.value(left_idx)
                    && let Some(right_idx) = self.mask.right(idx)
                    && let Some(right_value) = self.value(right_idx) {
                        // Note that this function call takes negation into account.
                        match self.prop_tree.operate(idx, left_value, right_value) {
                            Trit::False => {
                                self.mask.set(idx, Self::FALSE);
                                true
                            },
                            Trit::True => {
                                self.mask.set(idx, Self::TRUE);
                                true
                            },
                            Trit::Unknown => {
                                false
                            },
                        }
                    } else {
                        panic!("operators must have two children");
                    }
                },
            }
        } else {
            panic!("cannot resolve node which does not exist");
        }
    }

    /// This function assigns the value of the node at `idx` to `resolution`
    /// and attempts to resolve its way up the cofactor tree as far as it can.
    /// When the branch up from `idx` cannot be resolved any further, the index
    /// of the last node it was able to resolve is returned.
    fn simplify(self: &mut Self, mut idx: usize, resolution: bool) -> usize {
        // When setting values in the cofactor mask to literals, it is important to preserve negation from the prop tree.
        self.mask.set(idx, if self.prop_tree.negated(idx) ^ resolution {Self::TRUE} else {Self::FALSE});

        while let Some(parent_idx) = self.mask.parent(idx) {
            if !self.resolve(parent_idx) {
                break;
            }

            idx = parent_idx;
        }

        let value = self.mask.get(idx);

        self.clear_subtree(idx);
        self.mask.set(idx, value);

        idx
    }

    /// Intersects up to 32 cofactors together without performing any simplification.
    /// In node-existential terms, this is analogous to computing the bitwise AND of
    /// several cofactors.  Literals are preserved according to the intersected
    /// existential mask.  These literals will never conflict with eachother
    /// (assuming consistent variable assignment) because nodes can only be set to
    /// literals by Boolean annihilation or truth table resolution.
    fn warp_intersect(self: &Self, participation_mask: u32) -> CofactorArray {
        let mut literals = self.literal_mask();

        {
            // Compute the union of all literals.
            array_and(&mut literals, &self.mask.array);
            array_warp_or(&mut literals, participation_mask);

            // Mask out the literals that no longer appear in the intersected cofactor.
            let mut existential = self.existential_mask();
            array_warp_and(&mut existential, participation_mask);
            array_and(&mut literals, &existential);
        }

        let mut unknowns = self.unknown_mask();

        // Compute all the unknown values in the intersected cofactor.
        array_warp_and(&mut unknowns, participation_mask);
        array_and_repeating(&mut unknowns, repeating_bits(Self::UNKNOWN, 2));

        // Join the two (disjoint) sets of unknown and literal nodes.
        array_or(&mut unknowns, &literals);

        // Return the array we last wrote to.
        unknowns
    }

    /// After a call to `warp_intersect`, this function will determine which
    /// thread should handle further simplification from the given terminal
    /// index (or its sibling).  If simplification from the terminal index is
    /// necessary, the ID of the handler thread will be returned.  Otherwise,
    /// `None` will be returned.  This function must only be called after a call
    /// to `warp_intersect`.  If any of the involved cofactors are modified in
    /// the meantime, this function's behaviour is undefined.
    fn next_handler(self: &Self, mut thread_mask: u32, thread_id: u32, terminal_idx: usize) -> Option<u32> {
        // Further simplification is only possible for threads which have a terminal node in the cofactor.
        thread_mask = ballot_sync(thread_mask, self.value(terminal_idx).is_some());

        if Self::thread_active(thread_mask, thread_id) {
            // Threads which have reached the root node cannot simplify the cofactor any further, so omit them.
            thread_mask = ballot_sync(thread_mask, self.mask.parent(terminal_idx).is_some());

            if Self::thread_active(thread_mask, thread_id) {
                // Check which threads share terminal indices and parents.
                let same_parent_mask = match_any_sync(thread_mask, self.mask.parent(terminal_idx).unwrap() as u32);
                let same_terminal_mask = match_any_sync(thread_mask, terminal_idx as u32);

                // Check what other threads reached the sibling of this thread's terminal.
                let sibling_mask = same_parent_mask & !same_terminal_mask;

                if sibling_mask != 0 {
                    // Other threads terminated at this thread's terminal's sibling, so further simplification is necessary.
                    // We delegate further simplification to the same-parent thread with the lowest ID.
                    return Some(same_parent_mask.trailing_zeros());
                }
            }
        }

        None
    }

    /// Simplifies all occurrences of a single variable in a cofactor after
    /// resolving them to a given value.  This is a device function, and is
    /// intended to operate across a number of threads in a warp.  Each thread
    /// handles simplification of an individual occurrence of the variable.  The
    /// results from each thread are collected together in this function, and at
    /// least one thread will produce a canonical (maximally simplified) cofactor.
    /// The function returns the ID of a thread with a maximally simplified cofactor.
    pub fn warp_simplify(self: &mut Self, mut idx: usize, mut resolution: bool, participants: usize, thread_id: u32) -> u32 {
        // Note: These are for logging purposes only.
        let initial_resolution = resolution;
        let initial_variable = match self.prop_tree.payload(idx) {
            Payload::Variable(id) => id,
            _ => panic!("simplifying from a prop-tree node which is not a variable"),
        };

        let initial_participation_mask = Self::thread_mask(participants);
        let mut participation_mask = initial_participation_mask;
        let mut handler_id = Some(thread_id);

        while let Some(h_id) = handler_id && h_id == thread_id {
            // Have this thread simplify from its index.
            let terminal_idx = self.simplify(idx, resolution);

            // Have all threads intersect and update their cofactors.
            self.mask.array = self.warp_intersect(participation_mask);

            // Figure out which thread (if any) will perform further simplification.
            handler_id = self.next_handler(participation_mask, thread_id, terminal_idx);

            // Exchange information about which threads are performing futher simplification.
            // This helps determine the canonicity of the resulting cofactor (i.e. is it maximally simplified).
            participation_mask = redux_sync_or(participation_mask, (handler_id.is_some() as u32) << handler_id.unwrap_or(0));

            // Note: These logs are produced for testing purposes only.
            gpu_printf!("[var.occ.res: {}.{}.{}] CONTINUING PARTICIPANTS: {:X} (HANDLER: {}, TERMINAL: [{}] = {})\n", initial_variable, thread_id, initial_resolution, participation_mask, handler_id.unwrap_or(999), terminal_idx, self.mask.get(terminal_idx));

            // The terminal node of a handler thread is necessarily present in the intersected cofactor.
            // The terminals of other threads may not be present in the intersection, so avoid looking for them.
            if Self::thread_active(participation_mask, thread_id) {
                idx = terminal_idx;
                resolution = match self.mask.get(terminal_idx) {
                    Self::FALSE => false,
                    Self::TRUE => true,
                    _ => panic!("new handler's terminal node did not resolve or is not present in intersection"),
                };
            }
        }

        // Discover which threads have the maximally simplified intersection.
        // Return the ID of a single one of those threads deterministically across all threads.
        ballot_sync(initial_participation_mask, participation_mask == 0).trailing_zeros()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_repeating() {
        assert_eq!(0, repeating_bits(0, 1));
        assert_eq!(!0, repeating_bits(1, 1));
        assert_eq!(repeating_bits(0b0011, 4) & repeating_bits(0b1100, 4), 0);
        assert_eq!(!(repeating_bits(0b0011, 4) | repeating_bits(0b1100, 4)), 0);
        assert_eq!(repeating_bits(0xF0F0, 16) & repeating_bits(0x0F0F, 16), 0);
        assert_eq!(repeating_bits(0xF000000F, 32), 0xF000000F);

        assert_eq!(0, repeating_byte(0x00));
        assert_eq!(!0, repeating_byte(0xFF));
        assert_eq!(repeating_byte(0x55) & repeating_byte(0xAA), 0);
        assert_eq!(!(repeating_byte(0x55) | repeating_byte(0xAA)), 0);
    }

    #[test]
    fn test_array_binary_ops() {
        let mut result: CofactorArray = cofactor_array!(0);

        let a: CofactorArray = cofactor_array!(repeating_byte(0x55));
        let b: CofactorArray = cofactor_array!(repeating_byte(0xAA));
        
        array_overwrite(&mut result, &a);
        assert_eq!(result, a, "expected array_overwrite to overwrite result");

        array_or(&mut result, &b);
        assert_eq!(result, cofactor_array!(repeating_byte(0xFF)), "expected array_or to produce all 1s");

        array_and(&mut result, &b);
        assert_eq!(result, b, "expected array_and to produce b");

        array_and_repeating(&mut result, repeating_byte(0x55));
        assert_eq!(result, cofactor_array!(0), "expected array_and_repeating to produce all 0s");

        array_or_repeating(&mut result, repeating_byte(0x55));
        assert_eq!(result, a, "expected array_or_repeating to produce a");

        array_not(&mut result);
        assert_eq!(result, b, "expected array_not to produce b");

        array_xor(&mut result, &a);
        assert_eq!(result, cofactor_array!(!0), "expected array_xor to produce all 1s");

        array_xor_repeating(&mut result, repeating_byte(0xFF));
        assert_eq!(result, cofactor_array!(0), "expected array_xor_repeating to produce all 0s");
    }

    #[test]
    fn test_array_up_shift() {
        let mut result = cofactor_array!(repeating_byte(0xFF));
        const LAST_ELEMENT: usize = COFACTOR_ELEMENTS - 1;

        // Test 0-bit upshift.
        array_up_shift(&mut result, 0);
        assert_eq!(result, cofactor_array!(repeating_byte(0xFF)));

        // Test single-bit upshift.
        array_up_shift(&mut result, 1);
        assert_eq!(result[0], repeating_byte(0xFF).unbounded_shl(1));
        assert_eq!(result[1..], cofactor_array!(repeating_byte(0xFF))[1..]);
        result[0] = repeating_byte(0xFF);

        // Test single-element upshift.
        array_up_shift(&mut result, PACKED_ELEMENT_BITS);
        assert_eq!(result[0], 0);
        assert_eq!(result[1..], cofactor_array!(repeating_byte(0xFF))[1..]);
        result[0] = repeating_byte(0xFF);

        // Test multi-element upshift.
        array_up_shift(&mut result, PACKED_ELEMENT_BITS * LAST_ELEMENT);
        assert_eq!(result[LAST_ELEMENT], repeating_byte(0xFF));
        assert_eq!(result[..LAST_ELEMENT], cofactor_array!(0)[..LAST_ELEMENT]);
        result = cofactor_array!(repeating_byte(0xFF));

        // Test multi-element and multi-bit upshift.
        array_up_shift(&mut result, PACKED_ELEMENT_BITS * COFACTOR_ELEMENTS - 1);
        assert_eq!(result[LAST_ELEMENT], 1 << (PACKED_ELEMENT_BITS - 1));
        assert_eq!(result[..LAST_ELEMENT], cofactor_array!(0)[..LAST_ELEMENT]);
        result = cofactor_array!(repeating_byte(0xFF));

        // Test full upshift.
        array_up_shift(&mut result, PACKED_ELEMENT_BITS * COFACTOR_ELEMENTS);
        assert_eq!(result, cofactor_array!(0));
        result = cofactor_array!(repeating_byte(0xFF));

        // Test excessive upshift.
        array_up_shift(&mut result, PACKED_ELEMENT_BITS * (COFACTOR_ELEMENTS + 1) + PACKED_ELEMENT_BITS / 2);
        assert_eq!(result, cofactor_array!(0));
    }

    #[test]
    fn test_array_down_shift() {
        let mut result = cofactor_array!(repeating_byte(0xFF));
        const LAST_ELEMENT: usize = COFACTOR_ELEMENTS - 1;

        // Test 0-bit downshift.
        array_down_shift(&mut result, 0);
        assert_eq!(result, cofactor_array!(repeating_byte(0xFF)));

        // Test single-bit downshift.
        array_down_shift(&mut result, 1);
        assert_eq!(result[LAST_ELEMENT], repeating_byte(0xFF).unbounded_shr(1));
        assert_eq!(result[..LAST_ELEMENT], cofactor_array!(repeating_byte(0xFF))[..LAST_ELEMENT]);
        result[LAST_ELEMENT] = repeating_byte(0xFF);

        // Test single-element downshift.
        array_down_shift(&mut result, PACKED_ELEMENT_BITS);
        assert_eq!(result[LAST_ELEMENT], 0);
        assert_eq!(result[..LAST_ELEMENT], cofactor_array!(repeating_byte(0xFF))[..LAST_ELEMENT]);
        result[LAST_ELEMENT] = repeating_byte(0xFF);

        // Test multi-element downshift.
        array_down_shift(&mut result, PACKED_ELEMENT_BITS * LAST_ELEMENT);
        assert_eq!(result[0], repeating_byte(0xFF));
        assert_eq!(result[1..], cofactor_array!(0)[1..]);
        result = cofactor_array!(repeating_byte(0xFF));

        // Test multi-element and multi-bit downshift.
        array_down_shift(&mut result, PACKED_ELEMENT_BITS * COFACTOR_ELEMENTS - 1);
        assert_eq!(result[0], 1);
        assert_eq!(result[1..], cofactor_array!(0)[1..]);
        result = cofactor_array!(repeating_byte(0xFF));

        // Test full downshift.
        array_down_shift(&mut result, PACKED_ELEMENT_BITS * COFACTOR_ELEMENTS);
        assert_eq!(result, cofactor_array!(0));
        result = cofactor_array!(repeating_byte(0xFF));

        // Test excessive downshift.
        array_down_shift(&mut result, PACKED_ELEMENT_BITS * (COFACTOR_ELEMENTS + 1) + PACKED_ELEMENT_BITS / 2);
        assert_eq!(result, cofactor_array!(0));
    }
}