//! The vertical order of the intervals a sweep line crosses.
//!
//! A splay tree (D. D. Sleator and R. E. Tarjan, "Self-adjusting binary search
//! trees", Journal of the ACM 32(3):652-686, 1985). Its `O(log n)` amortized
//! bound holds for any sequence of searches, insertions and removals, whatever
//! the comparisons answer. That matters here: the edges of a loop that crosses
//! itself have no consistent vertical order, and `std`'s ordered maps promise
//! nothing about such keys, not even that they return.
//!
//! The tree stores the order only. Its nodes are numbered as they are inserted,
//! which is how the caller numbers its intervals.

use std::cmp::Ordering;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
struct Links {
    parent: usize,
    /// The subtrees below and above, in that order.
    child: [usize; 2],
}

/// An ordered sequence of nodes `0, 1, 2, ...`.
#[derive(Debug)]
pub(super) struct Status {
    links: Vec<Links>,
    root: usize,
    /// Comparisons and rotations so far, for tests of the cost.
    #[cfg(test)]
    pub(super) steps: usize,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            links: Vec::new(),
            root: NONE,
            #[cfg(test)]
            steps: 0,
        }
    }
}

impl Status {
    pub(super) fn clear(&mut self) {
        self.links.clear();
        self.root = NONE;
    }

    /// Search with `side`, which says where the target lies relative to a node.
    ///
    /// Returns the node the search ended at and its answer: `Equal` if the
    /// target was found, otherwise the side of that node on which it belongs,
    /// with no other node between. `None` if there are no nodes.
    pub(super) fn find(
        &mut self,
        mut side: impl FnMut(usize) -> Ordering,
    ) -> Option<(usize, Ordering)> {
        let mut node = self.root;
        if node == NONE {
            return None;
        }
        let found = loop {
            #[cfg(test)]
            {
                self.steps += 1;
            }
            let ordering = side(node);
            let next = match ordering {
                Ordering::Less => self.links[node].child[0],
                Ordering::Greater => self.links[node].child[1],
                Ordering::Equal => NONE,
            };
            if next == NONE {
                break (node, ordering);
            }
            node = next;
        };
        // Paying for the depth just walked is what the amortized bound is made
        // of, so this is not optional.
        self.splay(node);
        Some(found)
    }

    /// Add the next node directly above or below `neighbour`, or as the only
    /// one, and return its number.
    pub(super) fn insert(&mut self, place: Option<(usize, Ordering)>) -> usize {
        let node = self.links.len();
        let mut links = Links {
            parent: NONE,
            child: [NONE; 2],
        };
        if let Some((neighbour, ordering)) = place {
            let side = usize::from(ordering != Ordering::Less);
            self.splay(neighbour);
            let beyond = std::mem::replace(&mut self.links[neighbour].child[side], node);
            if beyond != NONE {
                self.links[beyond].parent = node;
            }
            links.parent = neighbour;
            links.child[side] = beyond;
        } else {
            self.root = node;
        }
        self.links.push(links);
        node
    }

    pub(super) fn remove(&mut self, node: usize) {
        self.splay(node);
        let [below, above] = std::mem::replace(&mut self.links[node].child, [NONE; 2]);
        for subtree in [below, above] {
            if subtree != NONE {
                self.links[subtree].parent = NONE;
            }
        }
        if below == NONE {
            self.root = above;
            return;
        }
        let mut highest = below;
        while self.links[highest].child[1] != NONE {
            highest = self.links[highest].child[1];
        }
        self.splay(highest);
        self.links[highest].child[1] = above;
        if above != NONE {
            self.links[above].parent = highest;
        }
    }

    /// Bring `node` to the root of its tree.
    fn splay(&mut self, node: usize) {
        loop {
            let parent = self.links[node].parent;
            if parent == NONE {
                break;
            }
            let grandparent = self.links[parent].parent;
            if grandparent != NONE {
                let straight = self.side_of(node, parent) == self.side_of(parent, grandparent);
                self.rotate_up(if straight { parent } else { node });
            }
            self.rotate_up(node);
        }
        self.root = node;
    }

    fn side_of(&self, node: usize, parent: usize) -> usize {
        usize::from(self.links[parent].child[1] == node)
    }

    /// Swap `node` with its parent, keeping the order.
    fn rotate_up(&mut self, node: usize) {
        #[cfg(test)]
        {
            self.steps += 1;
        }
        let parent = self.links[node].parent;
        let grandparent = self.links[parent].parent;
        let side = self.side_of(node, parent);
        let between = std::mem::replace(&mut self.links[node].child[1 - side], parent);
        self.links[parent].child[side] = between;
        if between != NONE {
            self.links[between].parent = parent;
        }
        if grandparent != NONE {
            let outer = self.side_of(parent, grandparent);
            self.links[grandparent].child[outer] = node;
        }
        self.links[parent].parent = node;
        self.links[node].parent = grandparent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// The nodes from lowest to highest.
    fn in_order(status: &Status) -> Vec<usize> {
        let (mut order, mut stack, mut node) = (Vec::new(), Vec::new(), status.root);
        while node != NONE || !stack.is_empty() {
            while node != NONE {
                stack.push(node);
                node = status.links[node].child[0];
            }
            if let Some(top) = stack.pop() {
                order.push(top);
                node = status.links[top].child[1];
            }
        }
        order
    }

    proptest! {
        /// Against a plain vector: every insertion lands beside its neighbour,
        /// every search ends where a linear scan does.
        #[test]
        fn keeps_the_order_a_vector_would(steps in prop::collection::vec((0_u8..4, any::<prop::sample::Index>()), 1..200)) {
            let mut status = Status::default();
            let mut model: Vec<usize> = Vec::new();
            for (action, index) in steps {
                if model.is_empty() {
                    model.push(status.insert(None));
                    continue;
                }
                let at = index.index(model.len());
                match action {
                    0 | 1 => {
                        let ordering = if action == 0 { Ordering::Less } else { Ordering::Greater };
                        let node = status.insert(Some((model[at], ordering)));
                        model.insert(at + usize::from(action), node);
                    }
                    2 => {
                        status.remove(model.remove(at));
                    }
                    _ => {
                        let rank = |node| model.iter().position(|other| *other == node);
                        let found = status.find(|node| Some(at).cmp(&rank(node)));
                        prop_assert_eq!(found, Some((model[at], Ordering::Equal)));
                        // A target between two nodes ends beside one of them.
                        let gap = status.find(|node| {
                            if rank(node) <= Some(at) { Ordering::Greater } else { Ordering::Less }
                        });
                        let expected = [Some((model[at], Ordering::Greater)), model.get(at + 1).map(|node| (*node, Ordering::Less))];
                        prop_assert!(expected.contains(&gap));
                    }
                }
                prop_assert_eq!(in_order(&status), model.clone());
            }
        }
    }
}
