kind: added
area: data-studio
page: user-guide/data-studio/text.md

Byte BPE has a third **Space handling** policy, `code_v3` (Code-aware), for code and prose alike: a run of spaces or tabs is one piece that BPE can merge, so eight spaces of indentation cost one token instead of eight; a single space before a word joins the word; and letters, digits and punctuation never share a piece, so a repeated fragment such as `assert_eq!(` cannot become one token. The default stays `whitespace_v1`, where every space is a token of its own. A vocabulary fitted with `code_v3` saves as `#cyxwiz-vocabulary-byte-bpe-v3` and needs an Engine that knows the policy; older vocabularies load as before.
