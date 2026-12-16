kind: fixed
area: graph-editor
page: user-guide/graph-editor/connect-nodes.md

Compile now refuses a Data Loader's Labels wired into a layer, an activation or a merge of the model, naming that node. Before, such a graph compiled and the node was given the batch's features, not its labels. Labels still go to a loss's targets or a metric, directly or through preprocessing steps such as One Hot Encode.
