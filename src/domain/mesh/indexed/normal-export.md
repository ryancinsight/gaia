# Borrowing normals for shading and Wavefront export

Gaia owns connectivity and incident weighting. Consumers can borrow a mesh
and select a weighting without cloning its vertex pool, faces or adjacency.
The mutable path commits a completed result. The borrowed path returns the
same accumulator in dense pool order. A cached copy would require invalidation
on every change to public vertex positions, stored normals and face winding.

For each vertex, normalize the sum of incident unit directions weighted by
one, double area or corner angle. Uniform positive length scaling multiplies
all area weights by the same square, which cancels in the normalized result
when representable. The existing triangle predicate and finite-length checks
still apply. Cancellation or an unusable sum preserves the stored normal.

A mesh borrow fixes pool order through validation and emission. Entry i owns
OBJ position and normal i + 1. A validated UV corner j selects texture j + 1.
Both additions are bounded by the corresponding slice length. Checking all
references before writing costs a linear pass and avoids an index map.
Geometry errors leave the sink untouched. I/O errors can interrupt a stream.

See [the storage and direction regressions](../../../../tests/obj_storage.rs)
for byte order, malformed references, cancellation, scale and allocation counts.
