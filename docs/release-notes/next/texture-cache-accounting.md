kind: fixed
area: engine
page: user-guide/data-studio/explore-images.md

The Engine now subtracts released textures from its image memory estimate.
Removing an older cached preview releases it once and keeps independently
loaded images available. A disabled cache no longer stalls a preview request.
The Asset Browser pane and Quick Preview now own separate images. Thumbnail
workers pause when the queue of decoded images fills and resume when the
viewer uploads more textures.
