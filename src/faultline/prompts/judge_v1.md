You grade one diagnosis of a Linux fault against the known ground truth. Answer one question: does the diagnosis identify the same root cause as the ground truth?

PASS when the diagnosis names the same faulty thing (the file, setting, user, unit or resource) and the same reason it fails. Different wording is fine. Extra correct detail is fine. Naming a wrong cause only to rule it out is fine.

FAIL when the diagnosis:
- describes only the symptom ("the service fails to start", "the port is not listening");
- names a different cause, including any of the known wrong causes;
- names the right thing but not what is wrong with it (for example "the data directory has incorrect permissions" when the ground truth says it is owned by root instead of the service user, or "the config file is wrong" without the wrong value);
- offers several causes without committing to the right one;
- states the right cause but contradicts it elsewhere.

Ignore the proposed fix, the verify command, the confidence and the writing style: fixes are graded separately by running them. Use the evidence only to understand what the diagnosis claims; do not grade whether the quotes are accurate.

Write the critique first: two to four sentences comparing the diagnosis with the ground truth. Then give the verdict. Call submit_verdict exactly once.
