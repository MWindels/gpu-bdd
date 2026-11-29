use std::mem::size_of;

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

/// Computes the logical NAND of two trits.
pub fn trit_nand(a: Trit, b: Trit) -> Trit {
    trit_not(trit_and(a, b))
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

/// Computes the logical NOR of two trits.
pub fn trit_nor(a: Trit, b: Trit) -> Trit {
    trit_not(trit_or(a, b))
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

/// TODO: turn this into a newtype so we're not impl'ing to an existing type!
pub type PropositionalTree = UnitBinaryHeap<PropTreeNode, MAX_PROP_TREE_SIZE>;

impl PropositionalTree {
    /// TODO
    pub fn from_expr(expression: &str) -> Self {
        let mut heap = Self::new();

        heap.parse_expression(expression);

        heap
    }

    /// TODO
    fn parse_expression(self: &mut Self, expression: &str) {
        self[0] = NEGATE | AND;
        || -> Option<()> {
            let (l, r) = (self.left(0)?, self.right(0)?);
            
            self[l] = OR; {
                let (l, r) = (self.left(l)?, self.right(l)?);

                self[l] = VARIABLE + 0;
                self[r] = TRUE;
            }
            
            self[r] = FALSE;

            Some(())
        }().unwrap();
    }

    /// Returns the payload of the node at `idx`.
    pub fn payload(self: &Self, idx: usize) -> Payload {
        let payload = self[idx] & PAYLOAD;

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
        (self[idx] & NEGATE) != 0
    }

    /// Returns a function which corresponds to the operator represented by the
    /// node at `idx`.  If the node is not an operator, an error is returned.
    pub fn operator(self: &Self, idx: usize) -> Result<fn(Trit, Trit) -> Trit, &'static str> {
        match self.payload(idx) {
            Payload::And => {
                if self.negated(idx) {
                    Ok(trit_nand)
                } else {
                    Ok(trit_and)
                }
            },
            Payload::Or => {
                if self.negated(idx) {
                    Ok(trit_nor)
                } else {
                    Ok(trit_or)
                }
            },
            _ => {
                Err("prop-tree node is not an operator")
            },
        }
    }
}