
# Appendix A: Lot records and reports {-}

Table 20 shows the twelve lot records from which the LLM wrote its reports. The lots were simulated from held-out predictions. The complete reports follow without changes.

«TA1()»

«REPS()»

# Appendix B: Instructions given to the LLM {-}

The study was carried out in an assistant session, not through a programming interface with fixed settings. The following text summarises the instructions for the two tasks. It is a description of the task as it was set and not a verbatim log.

**Blind labelling.** *Input:* eight contact sheets with 20 numbered objects each, front and back view side by side, without file names or labels. *Task:* Assign each number to exactly one class: H (healthy: normal colour, intact), D (discoloured: dark, brown, mouldy or stained areas), B (broken: missing part or exposed endosperm after breakage) or F (foreign matter: soil, stones or other material that is not a maize kernel). Mark a number as uncertain if two classes seem possible. Give an answer for all 160 numbers before the key is opened. *Order of work:* sheets 1 to 8, with all answers stored in one file whose checksum was recorded.

**Lot report.** *Input:* one lot record in JSON format. *Task:* Write a short report of 50 to 80 words for a seed officer. Use only numbers from the record. State the count and percentage of each class, the sound share with its interval, the limit, the decision exactly as recorded, and the number of kernels to be checked by an inspector. Name the main defect if one stands out. State that germination was not tested. Do not guess causes and do not give advice that goes beyond the record.

# Appendix C: Settings {-}

«TC()»

# Appendix D: Reproducibility checklist {-}

«TD()»

# Appendix E: Answers of the LLM in the blind test {-}

Fig. 20 shows one of the eight contact sheets as it was presented to the model. Table 26 lists all answers next to the labels of the repository.

«fig(20,'Contact sheet 5 of the blind test (objects 81 to 100). Each tile shows the front and the back view of one object. Images: repository of Prajapathi [[c:prajapathi]]',6.3)»

«TE()»

# Appendix F: Additional results {-}

Table 27 gives the recall per class for all methods, and Table 28 the lot simulation for the two sample sizes that are not shown in the main text.

«TF()»

«TG()»
