kind: fixed
area: user-guide
page: user-guide/data/speech-data.md

A graph with a Transformer Encoder whose heads only learn numbers, such as one duration for each text token (a Time Distributed layer into MSE, L1, Smooth L1 or Huber Loss), compiles without a Positional Encoding. Compile took the head for a BERT-style token classifier and refused the graph. A graph whose encoder leads to a class loss keeps that check.
