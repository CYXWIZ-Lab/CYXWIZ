kind: fixed
area: training
page: concepts/compute-back-ends.md

Training on a GPU keeps fewer copies of your data in memory. A dataset that is kept on the GPU for the run no longer also keeps a full copy in the PC's memory, and a graph whose batch feeds several nodes, or passes through Data Split or Data Loader, copies each batch once instead of once per connection. Results are unchanged.
