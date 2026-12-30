kind: security
area: deployment
page: user-guide/deployment/serve-a-model.md

**Model Serving answers the programs on your computer, and nobody else.** The server that **Deploy > Model Serving** starts now listens on `localhost` only: other computers in the network cannot ask your model any more, and requests from web pages in your browser are refused. To ask from another computer, carry the port through SSH; the page shows how. A port that another program uses is refused with a clear message.
