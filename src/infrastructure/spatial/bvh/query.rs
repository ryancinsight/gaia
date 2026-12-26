//! Iterative BVH traversal using a fixed-size stack.
//!
//! Avoids recursion and heap allocation during queries.  Node AABBs are read
//! without a token (pure spatial culling data); connectivity is read through a
//! [`TokenAccess`] permit (branded structural data).

use super::node::{BvhNodeKind, MAX_STACK_DEPTH};
use crate::domain::geometry::aabb::Aabb;
use crate::infrastructure::permission::{PermissionedArena, TokenAccess};

/// Iterative traversal of a flat-arena BVH, guided by a predicate on AABBs.
///
/// This is the single traversal body behind the overlap queries and
/// [`super::BvhTree::visit`], with `access` resolving to
/// `PermissionedArena::get` or `::get_shared` through [`TokenAccess`].  It
/// traverses with a `[u32; MAX_STACK_DEPTH]` stack; exact per-primitive checks
/// at leaves eliminate false positives from conservative union AABBs.
///
/// # Arguments
///
/// - `node_aabbs`  — node bounding boxes (token-free, pure geometry)
/// - `node_kinds`  — node connectivity (requires `access`)
/// - `indices`     — permuted primitive index table
/// - `prim_aabbs`  — source primitive AABBs for exact leaf-level checks
/// - `access`      — branded permit matching `node_kinds`
/// - `state`       — what `keep` depends on and `visit` changes
/// - `keep`        — whether anything within an AABB is of interest
/// - `visit`       — receives the index of each primitive that is kept
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of the tree are borrowed one by one, since connectivity needs a permit and boxes do not"
)]
pub(super) fn visit<'brand, A: TokenAccess<'brand>, S>(
    node_aabbs: &[Aabb],
    node_kinds: &PermissionedArena<'brand, BvhNodeKind>,
    indices: &[usize],
    prim_aabbs: &[Aabb],
    access: A,
    state: &mut S,
    keep: impl Fn(&S, &Aabb) -> bool,
    mut visit: impl FnMut(&mut S, usize),
) {
    if node_aabbs.is_empty() {
        return;
    }

    let mut stack = [0u32; MAX_STACK_DEPTH];
    let mut top: usize = 0;
    stack[top] = 0;
    top += 1;

    while top > 0 {
        top -= 1;
        let node_idx = stack[top] as usize;

        // Token-free AABB cull — ends with no borrow held.
        if !keep(state, &node_aabbs[node_idx]) {
            continue;
        }

        // `Copy` clone is a 12-byte register copy; the arena borrow ends
        // before we access `indices` or `prim_aabbs` below.
        let kind = *access.get(node_kinds, node_idx);

        match kind {
            BvhNodeKind::Leaf { start, end } => {
                for &prim_idx in indices.iter().take(end as usize).skip(start as usize) {
                    // Exact per-primitive check; eliminates false positives
                    // from the conservative union AABB of the leaf node.
                    if keep(state, &prim_aabbs[prim_idx]) {
                        visit(state, prim_idx);
                    }
                }
            }
            BvhNodeKind::Inner { left, right } => {
                // Push right first so left is popped first (DFS order).
                stack[top] = right;
                top += 1;
                stack[top] = left;
                top += 1;
            }
        }
    }
}
