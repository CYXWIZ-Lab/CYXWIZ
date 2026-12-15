# Export remote weights as a CyxModel package

The P2P Training panel now preserves the names and shapes of downloaded
Float32 parameters when exporting a `.cyxmodel` file. It writes an
uncompressed archive and keeps the previous file if decoding fails.
Raw exports skip copying graph and training history data.
The current node format requires matching byte order and word size.
