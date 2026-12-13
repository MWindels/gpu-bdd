use std::mem::size_of;
use std::collections::HashSet;

use cuda_core::DeviceCopy;

use super::binary_tree::{BinaryHeap, UnitBinaryHeap};

/// A three-state analogue to Boolean values.
pub enum Trit {
    Unknown,
    False,
    True,
}

/// Computes the negation of a trit.
pub fn trit_not(a: Trit) -> Trit {
    match a {
        Trit::False => Trit::True,
        Trit::True => Trit::False,
        Trit::Unknown => Trit::Unknown,
    }
}

/// Computes the logical AND of two trits.
pub fn trit_and(a: Trit, b: Trit) -> Trit {
    match a {
        Trit::False => Trit::False,
        Trit::True => b,
        Trit::Unknown => match b {
            Trit::False => Trit::False,
            _ => Trit::Unknown,
        }
    }
}

/// Computes the logical OR of two trits.
pub fn trit_or(a: Trit, b: Trit) -> Trit {
    match a {
        Trit::True => Trit::True,
        Trit::False => b,
        Trit::Unknown => match b {
            Trit::True => Trit::True,
            _ => Trit::Unknown,
        },
    }
}

pub type PropTreeNode = u8;

const PROP_TREE_NODE_BITS: usize = 8 * size_of::<PropTreeNode>();

const NEGATE: PropTreeNode = 1 << (PROP_TREE_NODE_BITS - 1);
const PAYLOAD: PropTreeNode = !0 >> 1;

// The default all-zero prop-tree node.
const NULL: PropTreeNode = 0;

// Prop-tree operator indices.
const AND: PropTreeNode = 1;
const OR: PropTreeNode = 2;

// Prop-tree literal indices.
const FALSE: PropTreeNode = 3;
const TRUE: PropTreeNode = 4;

/// Prop-tree variables start at this index.
const VARIABLE: PropTreeNode = 5;

/// A more rust-like representation of a prop tree node's payload.
pub enum Payload {
    Null,
    And,
    Or,
    Literal(bool),
    Variable(PropTreeNode),
}

pub const MAX_VARIABLE_OCCURRENCES: usize = (PAYLOAD - VARIABLE) as usize;
pub const MAX_PROP_TREE_SIZE: usize = 2 * MAX_VARIABLE_OCCURRENCES;
pub const MAX_PROP_TREE_HEIGHT: usize = 8 * size_of::<usize>() - (MAX_PROP_TREE_SIZE.leading_zeros() as usize);

type PropositionalTreeHeap = UnitBinaryHeap<PropTreeNode, MAX_PROP_TREE_SIZE>;

/// TODO
#[derive(Copy, Clone, DeviceCopy)]
pub struct PropositionalTree {
    heap: PropositionalTreeHeap,
}

impl PropositionalTree {
    /// TODO
    pub fn new(expression: &str) -> Self {
        let mut new = Self {
            heap: PropositionalTreeHeap::new(),
        };

        new.parse_expression(expression);

        new
    }

    /// TODO
    fn parse_expression(self: &mut Self, expression: &str) {
        self.heap[0] = NEGATE | AND;
        || -> Option<()> {
            let (l, r) = (self.heap.left(0)?, self.heap.right(0)?);
            
            self.heap[l] = OR; {
                let (l, r) = (self.heap.left(l)?, self.heap.right(l)?);

                self.heap[l] = VARIABLE + 0;
                self.heap[r] = AND; {
                    let (l, r) = (self.heap.left(r)?, self.heap.right(r)?);

                    self.heap[l] = VARIABLE + 0;
                    self.heap[r] = VARIABLE + 1;
                }
            }
            
            self.heap[r] = OR; {
                let (l, r) = (self.heap.left(r)?, self.heap.right(r)?);

                self.heap[l] = NEGATE | OR; {
                    let (l, r) = (self.heap.left(l)?, self.heap.right(l)?);

                    self.heap[l] = VARIABLE + 1;
                    self.heap[r] = FALSE;
                }
                self.heap[r] = NEGATE | VARIABLE + 0
            }

            Some(())
        }().unwrap();
    }

    /// Returns an iterator which produces indices into the tree depth first.
    pub fn depth_first_traversal(self: &Self, start_idx: usize) -> PropositionalTreeIterator<'_> {
        PropositionalTreeIterator::new(self, start_idx)
    }

    /// Returns the payload of the node at `idx`.
    pub fn payload(self: &Self, idx: usize) -> Payload {
        let payload = self.heap[idx] & PAYLOAD;

        match payload {
            NULL  => Payload::Null,
            AND => Payload::And,
            OR => Payload::Or,
            FALSE => Payload::Literal(false),
            TRUE => Payload::Literal(true),
            _ => Payload::Variable(payload - VARIABLE),
        }
    }

    /// Returns a Boolean denoting whether or not the node at `idx` is negated.
    pub fn negated(self: &Self, idx: usize) -> bool {
        (self.heap[idx] & NEGATE) != 0
    }

    /// Assuming that the node at `idx` represents an operator, this function
    /// returns the result of applying that operator to two trits.  If the node
    /// at `idx` is not an operator, the function panics.
    pub fn operate(self: &Self, idx: usize, a: Trit, b: Trit) -> Trit {
        let mut result = match self.payload(idx) {
            Payload::And => trit_and(a, b),
            Payload::Or => trit_or(a, b),
            _ => panic!("prop-tree node is not an operator"),
        };

        if self.negated(idx) {
            result = trit_not(result);
        }

        result
    }

    /// Returns an iterator which produces all unique variables in the tree.
    pub fn variables(self: &Self) -> impl Iterator<Item = PropTreeNode> {
        let mut variables = HashSet::new();

        for idx in self.depth_first_traversal(0) {
            if let Payload::Variable(var) = self.payload(idx) {
                variables.insert(var);
            }
        }

        variables.into_iter()
    }

    /// Returns an iterator which produces all unique occurrences of a variable in the tree.
    pub fn variable_occurrences(self: &Self, variable: PropTreeNode) -> impl Iterator<Item = usize> {
        let mut occurrences = vec!();

        for idx in self.depth_first_traversal(0) {
            if let Payload::Variable(var) = self.payload(idx) && var == variable {
                occurrences.push(idx);
            }
        }

        occurrences.into_iter()
    }
}

/// An iterator which traverses a propositional tree depth-first.
pub struct PropositionalTreeIterator<'p> {
    prop_tree: &'p PropositionalTree,
    idx_stack: [usize; MAX_PROP_TREE_HEIGHT],
    idxes: usize,
}

impl<'p> PropositionalTreeIterator<'p> {
    /// Creates a new iterator for a propositional tree.
    fn new(prop_tree: &'p PropositionalTree, start_idx: usize) -> Self {
        let mut iterator = Self {
            prop_tree,
            idx_stack: [0; MAX_PROP_TREE_HEIGHT],
            idxes: 0,
        };

        iterator.push(if start_idx < MAX_PROP_TREE_SIZE {Some(start_idx)} else {None});

        iterator
    }

    /// Pushes an index to the iterator's internal stack for future processing.
    /// If `None` or an index to a null node are supplied to this function, the
    /// function adds nothing to the stack.
    fn push(self: &mut Self, optional_idx: Option<usize>) {
        if let Some(idx) = optional_idx {
            if !matches!(self.prop_tree.payload(idx), Payload::Null) {
                self.idx_stack[self.idxes] = idx;
                self.idxes += 1;
            }
        }
    }

    /// Pops an index from the iterator's internal stack.  If the stack is
    /// empty, `None` is returned.
    fn pop(self: &mut Self) -> Option<usize> {
        if self.idxes > 0 {
            self.idxes -= 1;

            Some(self.idx_stack[self.idxes])
        } else {
            None
        }
    }
}

impl Iterator for PropositionalTreeIterator<'_> {
    type Item = usize;

    fn next(self: &mut Self) -> Option<Self::Item> {
        if let Some(next) = self.pop() {
            self.push(self.prop_tree.heap.right(next));
            self.push(self.prop_tree.heap.left(next));

            Some(next)
        } else {
            None
        }
    }
}