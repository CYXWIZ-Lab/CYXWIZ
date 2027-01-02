kind: fixed
area: training
page: user-guide/training/checkpoints-and-early-stopping.md

**A resumed run numbers its validated epochs right.** With **Validate every** in the Data Loader above 1, a run that ended between two of them and was resumed for more epochs showed later validation values at the wrong epoch, lost the value of the epoch it had ended with, and did not know its best epoch. A checkpoint now keeps the number of every epoch that validated, so the epochs stay right after several resumes and after a change of **Validate every**.
