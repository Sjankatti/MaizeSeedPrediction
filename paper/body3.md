# Discussion

## Main findings

The first question of this paper was whether the classifier looks at the kernel. On this corpus the answer is reassuring, but only after the audit. The class can be guessed far above chance from a neighbour, from the brightness of a black background or from an outline. The deep models did not need these cues, and removing them cost almost nothing. A reader who saw only the accuracy of 99% could not have known this. The same accuracy also hides a dependence on the training material: discoloured kernels of a group that was absent from training were recognised in «pc(SH['second']['absent'],0)» of the cases only.

The second question concerned the value of generative AI. The answer depends on the task. «P.gen_disc» The multimodal LLM recognised kernels far better than earlier results for leaves and weeds would suggest [[c:ageval,ranario]]. Three explanations are possible. The model is newer than those tested in the earlier studies. The task has only four classes that differ in colour and shape. Finally, the images show one object on black, and are close to ideal. We cannot separate these explanations here.

The third question was whether the output supports a decision. Calibrated probabilities, class-conditional referral and an interval for the sound share are cheap additions to any classifier. They change the output from "99% accurate" to statements an inspector can act on: accept, reject, sample more, and look at these five kernels.

## Comparison with published results

GrainSet reports 97.9% accuracy and a macro F1 score of 94.1% for its best model on about 19,000 maize kernels with more defect types [[c:grainset]]. Studies on other collections with broken, discoloured and pure kernels report 91% to 96% [[c:nagar,alkanan,song]]. The repository from which our data come reports 96.8% and 96.9% for a MobileNetV2 classifier on 2,000 images of its three kernel classes, where the test images also served as validation data [[c:prajapathi]].

Our values are higher, but this must not be read as progress over those studies. Our corpus is smaller and more balanced, two views per kernel are used, foreign matter is easy, and rare defect types are absent. The more useful comparison is internal: a support vector machine on 54 simple features reaches 98.6% on the same data. The corpus is easy, and future work should prefer harder material to further gains on it.

## A minimum audit for single-kernel studies

Based on the results, we suggest that studies on single-kernel images report the following items. All of them are inexpensive.

1. *Grouped splits.* State how many physical kernels exist and keep all views and all augmented copies of a kernel together.
2. *Object-removed test.* Train the same classifier on images from which the kernel has been deleted. Report its accuracy next to the main result.
3. *Isolated test.* Report the main result on kernels isolated on a uniform background.
4. *Size and blur control.* If classes differ in original crop size, repeat the experiment at a common resolution.
5. *Simple baseline.* Report a classifier on colour and shape statistics.
6. *Batch information.* Record which kernels were scanned together. If possible, scan classes in mixed order. This would remove the neighbour and background cues at the source.

The last item is a recommendation to those who build collections. When all kernels of one class are scanned in one session, session and class cannot be separated afterwards by any statistical method.

## Use in practice

A laboratory could introduce the method in four steps. It would first photograph some hundred kernels per class with its own device, in mixed order, and label them with two inspectors. It would then fit the linear heads and the conformal thresholds, which takes minutes. In a trial period, all kernels would be inspected by hand as well, and the coverage of the prediction sets would be monitored. Only then would clear cases be handled automatically, and a random sample of them would still be inspected, because the referral step can miss object types that were absent from training (Section 6.9).

Two rules follow from our experiments. After any change to the camera or light, the heads must be refitted, because a blurred lens alone reduced the accuracy of the best small encoder to «pc(RB['Gaussian blur, sd 3 px']['MobileNetV3-L']['shift'],0)». And the decision about a lot must come from the rule, not from the LLM. The LLM may phrase the result, but a rule or a person must check the text.

A visual assessment complements the official tests and does not replace them. Certification also requires a germination test, and in India at least 90% of maize seed must germinate [[c:imscs]]. A kernel can look perfect and be dead.

## Limitations

**Provenance.** The foreign matter images can be traced to GrainSet. For the other three classes, the repository gives no origin. The licence situation is also not fully clear: the repository contained no licence file when we downloaded it, and GrainSet is described as CC BY 4.0 in one place and as CC BY-NC-SA 4.0 in another. Authors who reuse the images should contact the owners.

**No external test.** All images appear to come from one type of device. We had no second collection with the same classes, so the results describe performance under constant conditions. The robustness experiment imitates changes in imaging but does not replace new data.

The experiments of Section 6.9 give a first impression of the possible loss: recall for one group of discoloured kernels fell to «pc(SH['second']['absent'],0)» when this group was missing from the training data.

**Labels.** We used the labels of the repository. Section 6.7 shows that some are debatable. Agreement between inspectors could not be measured.

**Shortcuts may remain.** Isolation removes neighbours that are separate from the kernel and the background level, but touching neighbours can survive. It does not remove differences in illumination or colour balance on the kernel itself, which may also vary between scanning sessions. Because session and class are not separable in this corpus, part of the accuracy may still reflect the session.

**Artificial proportions.** Between 15% and 31% of the objects belong to each class. In real lots, defects are rare. The lot simulation accounts for this by resampling, but it reuses a limited number of defective kernels.

**Counts, not weights.** Certification rules refer to weight, and treat large fragments as pure seed. Images without a scale do not allow this conversion.

**The LLM test is small and special.** One model, 160 objects and one session were used. The model had seen seven labelled examples per class and knew that the sample was balanced. The same model assisted in the preparation of this study. We cannot exclude that images of GrainSet or the repository were part of its training data. Results for other models or prompts may differ.

**Reports.** The twelve reports were written by one model in one session. The altered reports were created by us, and the list of terms was known when the examples were written. The detection rates describe these examples only.

**Small generative models.** The diffusion models were small enough for two processor cores. Large pretrained generators could give different results.

## Future work

The most valuable next step is a collection with mixed scanning order, known seed lots, several devices, weights and a germination test for every kernel. It would allow one to ask how well visual quality predicts emergence, which no current public collection with two views can answer. A public set of colour images with germination outcomes exists [[c:chengerm]] and could be a starting point. Second, the LLM reader should be tested on the kernels that a small model refers, and with several models and repetitions. Third, reports should be restricted to approved sentence types, and seed officers should judge whether they are useful.

# Conclusion

We studied visual quality assessment of maize kernels with deep learning and generative AI on 1,300 objects photographed from two sides. SymFuse, a blend of five pretrained encoders with an order-free fusion of both views, reached «pc(ma('SymFuse (proposed)','acc'))» accuracy in repeated cross-validation at kernel level. Its advantage over a single small encoder was not significant in accuracy, but its probabilities were much better calibrated. An audit showed that «pc(RB['Kernel removed, surroundings kept']['MobileNetV3-L']['retrain'],0)» accuracy is possible without seeing the kernel at all, and that the result nevertheless holds when all surroundings are removed. We recommend this audit for every study on single-kernel images. The accuracy also depends on training data that cover the variation of the kernels. When one group of discoloured kernels was left out of training, only «pc(SH['second']['absent'],0)» of them were recognised, and foreign matter that had not been seen in training was mostly taken for broken kernels.

«P.gen_conc» A multimodal LLM labelled «pc(LLM['acc'])» of 160 blind-test objects correctly after seven examples per class, which is better than a linear classifier with the same examples and similar to a fully trained model. LLM-written lot reports were free of errors, and a rule-based verifier detected nearly all changed numbers, classes and decisions, but no unsupported claims in unexpected wording.

At lot level, a plain count with an exact interval was as good as statistical correction, and 400 kernels were enough for a clear decision about most good and poor lots. The approach needs no graphics processor. Before any practical use, it must be tested on images from other devices, on real seed lots and against germination results.
