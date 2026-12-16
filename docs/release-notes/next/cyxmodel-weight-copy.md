# Lower allocation volume during CyxModel export

The Engine now transfers each serialized tensor buffer directly to the
archive writer. This avoids a second copy of each tensor during export.
The file format and the steps for saving and reopening a model stay the same.
