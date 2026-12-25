# Results

## Shortcut audit

Fig. 5 and Table 5 show how much of the class can be learned from inputs in which the surface of the kernel is not visible. Guessing the most common class would be right in 30.8% of the cases.

«fig(5,'Accuracy of classifiers trained and tested on altered inputs. Orange bars mark inputs in which the surface of the kernel is not visible. Every orange bar lies far above the share of the largest class',5.9)»

**Neighbours.** With only the neighbours visible, a classifier is correct for «pc(CTX['Neighbours only']['acc'])» of all objects. Among the objects that have a visible neighbour, it is correct for «pc(CTX['Neighbours only']['acc_with_neigh'])». The neighbour thus gives away the class in most cases, because objects of one class were scanned together.

**Background level.** Seven simple statistics of the nearly black background are enough for «pc(CTX['Background level only']['acc'])» accuracy. The mean background brightness differs between classes by about one grey level out of 255 (for example, «f'{CTX["bg"][0][1]:.1f}'» for healthy and «f'{CTX["bg"][1][1]:.1f}'» for discoloured kernels in the green channel). This is invisible to a person and easy for a model to use.

**Size.** The four crop dimensions alone give «pc(CTX['Crop size only']['acc'])», with a recall of «pc(CTX['Crop size only']['rec'][3],0)» for foreign matter.

**Outline and surroundings.** The outline of the central object, drawn as a white shape on black, gives «pc(RB['Silhouette only']['MobileNetV3-L']['retrain'])». When the object is deleted and everything else is kept, the classifier still reaches «pc(RB['Kernel removed, surroundings kept']['MobileNetV3-L']['retrain'])». This last input combines neighbours, background level and the crop shape.

«T.ctx»

The second half of the audit asks whether these cues are *needed*. They are not. When every object is isolated on pure black, the MobileNetV3-Large head reaches «pc(CTX['Kernel on pure black']['acc'])», compared with «pc(np.mean([x['acc'] for x in M['MobileNetV3-L']]))» on the crops as distributed. A head trained on ordinary crops and tested on crops without neighbours loses less than one percentage point («pc(RB['None (reference)']['MobileNetV3-L']['shift'])» to «pc(RB['Neighbours removed']['MobileNetV3-L']['shift'])»). The surface of the kernel therefore carries enough information by itself, and the models used mainly this information. A high score alone could not have shown this. A model that relied on neighbours alone would also have looked respectable.

**Blur.** To remove the blur cue, all crops were reduced to 96 pixels and enlarged again, so that kernels and particles are equally blurred. After retraining, accuracy stays between «pc(min(v['train_low_test_low']['acc'] for v in R['lowres'].values()))» and «pc(max(v['train_low_test_low']['acc'] for v in R['lowres'].values()))» for the five encoders. Foreign matter remains almost perfectly recognised, so its detection does not depend on blur. Table 24 gives the values for each encoder, including the case in which a head trained on sharp images is tested on blurred ones.

«T.low»

**View leakage.** Table 6 compares random folds over images with folds over kernels. For linear heads the difference is at most «f'{100*max(np.mean(R["leak"][b]["linear|image"])-np.mean(R["leak"][b]["linear|kernel"]) for b in R["leak"]):.1f}'» percentage points. A nearest-neighbour classifier, which can exploit similar images directly, gains «f'{100*(np.mean(R["leak"]["MobileNetV3-L"]["1-NN|image"])-np.mean(R["leak"]["MobileNetV3-L"]["1-NN|kernel"])):.1f}'» points for MobileNetV3-Large and «f'{100*(np.mean(R["leak"]["ResNet-50"]["1-NN|image"])-np.mean(R["leak"]["ResNet-50"]["1-NN|kernel"])):.1f}'» for ResNet-50. On this corpus, view leakage inflates results only slightly. We nevertheless keep both views together, since the effect cannot be known in advance.

«T.leak»

## Classification performance

Table 7 lists the main results and Fig. 6 shows the accuracies with their intervals. SymFuse reaches an accuracy of «pc(ma('SymFuse (proposed)','acc'),2)» and a macro F1 score of «f4(ma('SymFuse (proposed)','f1'))», which is the highest value in both columns. It makes about nine errors among 1,300 objects.

«T.main»

«fig(6,'Accuracy of all methods with 95% bootstrap intervals. The intervals of all deep models overlap widely',5.9)»

The differences are small, and Table 8 puts them in perspective. After correction for multiple comparisons, SymFuse is significantly better only than the random forest on handcrafted features. Its lead over the best single encoder, MobileNetV3-Large, is «f'{100*R["tests"]["MobileNetV3-L"]["diff"]:.2f}'» percentage points, about one object in 1,300, and is not significant. Its lead over a blend with equal weights is «f'{100*R["tests"]["Uniform blend"]["diff"]:.2f}'» points. On accuracy alone, a user would lose nothing by choosing the smallest encoder.

«T.tests»

The benefit of SymFuse lies in its probabilities. The expected calibration error falls from «f4(ma('Uniform blend','ece'))» for the equal blend and «f4(ma('MobileNetV3-L','ece'))» for the best single encoder to «f4(ma('SymFuse (proposed)','ece'))». The negative log-likelihood falls from «f4(ma('Uniform blend','nll'))» and «f4(ma('MobileNetV3-L','nll'))» to «f4(ma('SymFuse (proposed)','nll'))». The equal blend is too cautious: it is right more often than its probabilities suggest (Fig. 8). The fitted weights add up to «f'{np.sum(np.mean(R["weights"],0)):.2f}'» on average, which sharpens the probabilities and removes most of this gap. Calibrated probabilities matter for the later steps, because referral and lot estimates depend on them.

«fig(8,'Predicted probability of the chosen class against observed accuracy, pooled over three repetitions, with bins divided at 0.70, 0.90 and 0.97. Labels give the average number of objects per bin for SymFuse. The dashed line marks perfect calibration',4.4)»

Handcrafted features deserve a remark. A support vector machine on 54 simple values per view reaches «pc(ma('Handcrafted + SVM','acc'),2)». The four classes are thus fairly easy to separate under controlled light, and high accuracy on this corpus is weak evidence for the superiority of any deep model.

Table 9 and Fig. 7 (left) break the results down by class. Foreign matter is recognised without error. Most errors are discoloured kernels that are called healthy, «f'{np.mean([x["cm"] for x in M["SymFuse (proposed)"]],0)[1][0]:.1f}'» on average per repetition.

«T.cls»

«fig(7,'Confusion matrices. Left: SymFuse, mean of three repetitions of cross-validation. Right: LLM reader on the 160 blind-test objects',6.0)»

«P.iso»

## Ablation of views and encoders

Table 10 compares ways of using the two views. The front view alone is «f'{100*(np.mean([np.mean([x["acc"] for x in R["views"][b]["Mean and difference (proposed)"]])-np.mean([x["acc"] for x in R["views"][b]["Front view only"]]) for b in R["views"]])):.1f}'» percentage points worse than both views, averaged over the five encoders, and the back view alone «f'{100*(np.mean([np.mean([x["acc"] for x in R["views"][b]["Mean and difference (proposed)"]])-np.mean([x["acc"] for x in R["views"][b]["Back view only"]]) for b in R["views"]])):.1f}'» points worse. At an error rate near 1%, this removes roughly 40% to 50% of the errors. A second camera is therefore a better investment than a larger network.

«T.views»

How the views are combined matters little. Averaging the scores of the views, averaging their features, and using the mean with the absolute difference all lie within 0.2 points for each encoder. The difference term is best for three encoders and slightly worse than the plain mean for two. We keep it because it is free of cost and symmetric, but the data do not show that it is necessary.

Table 11 removes one encoder at a time from the equal blend. No removal changes accuracy by more than «f'{100*max(abs(np.mean([x["acc"] for x in v])-ma("Uniform blend","acc")) for v in R["loo"].values()):.1f}'» points. The blend is redundant, and a subset of two or three encoders would serve equally well in practice. The fitted weights are largest for EfficientNet-B0 and MobileNetV3-Large and smallest for ResNet-50.

«T.loo»

## End-to-end training

«P.ft»

«T.ft»

«fig(18,'Training of MobileNetV3-Large on both views. Thin lines: five folds. Thick lines: mean. Accuracy on held-out kernels is shown for information and was not used to select an epoch',6.0)»

## Robustness to changes in imaging

Fig. 9 and Table 12 show the effect of changed images. Rotation, exposure and moderate colour casts do little harm. The other changes separate the encoders clearly. When the head was trained on clean images, blur reduced the accuracy of MobileNetV3-Large to «pc(RB['Gaussian blur, sd 3 px']['MobileNetV3-L']['shift'])» and that of EfficientNet-B0 to «pc(RB['Gaussian blur, sd 3 px']['EfficientNet-B0']['shift'])». Grey images reduced them to «pc(RB['Grey scale']['MobileNetV3-L']['shift'])» and «pc(RB['Grey scale']['EfficientNet-B0']['shift'])».

«fig(9,'Accuracy under nine changes of the test images. Orange: linear head trained on clean images. Green: head trained on images with the same change',6.3)»

«T.rob»

When the head is retrained on images with the same change, accuracy returns to at least «pc(min(RB[k][b]['retrain'] for k in RBK for b in ('MobileNetV3-L','EfficientNet-B0')))» in every case. The information is still in the image, but the decision boundary has moved. This has a practical meaning. The best model on clean images is the most fragile one under blur, and accuracy on the benchmark does not reveal it. After any change of camera, lens or light, a small labelled sample should be used to refit the linear head, which takes seconds. The high accuracy on grey images also shows that colour is helpful but not essential.

## What the classifier looks at

Fig. 10 shows occlusion maps [[c:zeiler]] for eight test objects. A dark square was moved over one view, and the map records how much the evidence for the true class falls. In healthy and discoloured kernels, the decisive region is the centre of the kernel, including the germ and mould spots. In broken kernels it is the fracture.

«fig(10,'Occlusion maps for the front view of eight held-out objects. Bright areas mark positions at which a dark square lowers the evidence for the true class most. Examples were chosen among the objects with the strongest response of their class',6.3)»

The maps were also summarised for 48 test objects, 12 per class. On average, «pc(RB['_occ']['0'][0],0)» of the total positive response lies on the central object for healthy kernels, «pc(RB['_occ']['1'][0],0)» for discoloured kernels, «pc(RB['_occ']['3'][0],0)» for foreign matter and «pc(RB['_occ']['2'][0],0)» for broken kernels. The central object covers «pc(RB['_occ']['0'][1],0)», «pc(RB['_occ']['1'][1],0)», «pc(RB['_occ']['3'][1],0)» and «pc(RB['_occ']['2'][1],0)» of the image respectively. Broken kernels are the exception: the response is spread evenly between the object and the area around it. Part of this is expected, since breakage is visible at the edge and in the missing part. Part of it may also reflect the surroundings, so isolation is most advisable for this class.

## Errors

Eight objects were misclassified by SymFuse in all three repetitions, and two more in one or two of them. Fig. 16 shows the eight persistent errors together with the four errors of the LLM reader. Six of the eight are discoloured kernels called healthy, and all six come from the second numbering group of the discoloured class. In this group «pc(ERR2,1)» of the predictions are wrong, whereas in the first group none is. The second group is more varied. Its kernels range from almost black to almost normal: «pc(BR2)» of them have a mean brightness above 140 (on a scale to 255), a level that every healthy kernel exceeds and no kernel of the first group reaches.

«fig(16,'Misclassified objects, front and back view. L: errors of the LLM reader. S: errors of SymFuse in all three repetitions. The arrow leads from the label in the repository to the prediction',6.3)»

Several of these cases are open to debate. One kernel labelled discoloured shows a small dark spot in the germ and is otherwise sound. Another is labelled broken but has an intact outline with an exposed germ. Whether such a kernel is acceptable depends on the grading rule in force. The remaining error of about 0.7% is therefore partly a disagreement about labels, and an expert should review these images before anyone tries to lower it further.

## Conformal referral

Fig. 11 and Table 13 summarise the referral step. The observed coverage is at least as high as the target for every class and every level tested. At a target of 98%, «pc(1-R['conf']['0.02']['class'][5])» of the objects are referred, and the accuracy on the others is «pc(R['conf']['0.02']['class'][6],2)». At 95%, «pc(1-R['conf']['0.05']['class'][5])» are referred and the accuracy on the others rises to «pc(R['conf']['0.05']['class'][6],2)».

«fig(11,'Conformal referral. Left: observed coverage per class for class-conditional thresholds; the dashed line marks the target. Right: share of objects sent to an inspector',6.2)»

«T.conf»

A single threshold for all classes also meets the overall target, but not for each class. At a target of 95%, it covers foreign matter in «pc(R['conf']['0.05']['overall'][4])» and broken kernels in only «pc(R['conf']['0.05']['overall'][3])» of the cases. Class-conditional thresholds raise the latter to «pc(R['conf']['0.05']['class'][3])» with nearly the same referral rate. At targets of 98% and below, every referred object has an *empty* set, which means that no class fits well enough. This is a natural warning for unusual objects. Only at 99% do some sets hold several classes.

A higher error level refers more objects because the classifier is nearly perfect: thresholds become so strict that even correct, slightly less confident predictions are excluded. For this corpus, a target of 98% is a sensible compromise. It sends about one object in 85 to an inspector.

## Kernels unlike the training data

Cross-validation tests a model on objects that resemble its training data. A laboratory will meet kernels that do not. Two experiments imitate this situation.

**A missing subgroup.** The discoloured class consists of two numbering groups of 200 kernels. We trained SymFuse with only one group and tested it on the other. For comparison, it was trained with the same number of discoloured kernels drawn from both groups. The first group is recognised completely in both cases. The second is not: its recall falls from «pc(SH['second']['mixed'],0)» to «pc(SH['second']['absent'],0)» when the group is absent from training (Fig. 21, left). About one in five of these discoloured kernels would then be accepted as another class.

«fig(21,'Left: recall for each numbering group of the discoloured class when it is present in or absent from training, with the same number of discoloured training kernels. Right: share of objects of an unseen class that are referred to an inspector by class-conditional conformal sets',6.0)»

This result qualifies the accuracy of 99.3%. The high value depends on training examples that cover the variation of the test kernels. Two groups that were presumably collected under similar conditions are enough to change recall by «f'{100*(SH["second"]["mixed"]-SH["second"]["absent"]):.0f}'» percentage points. Differences between farms, varieties and years are likely to be larger.

**A missing class.** We removed one class from training and presented its objects to the remaining three-class model. A safe system would refer all of them. Table 29 and Fig. 21 (right) show that this is only partly the case. At a target coverage of 95%, «pc(NV('2')['flag']['0.05'][0],0)» of unseen broken kernels and «pc(NV('1')['flag']['0.05'][0],0)» of unseen discoloured kernels are referred. For foreign matter, the value is only «pc(NV('3')['flag']['0.05'][0],0)», and at 98% it is «pc(NV('3')['flag']['0.02'][0],0)». Most of these stones and soil lumps are confidently called broken kernels.

«T.novel»

Conformal prediction makes no promise for this case. Its guarantee holds for objects from the same population as the calibration data. The highest class probability still separates unseen from known objects fairly well (area under the ROC curve «f3(min(v['auc'] for v in SH['novel'].values()))» to «f3(max(v['auc'] for v in SH['novel'].values()))»), but the thresholds are not set for this purpose. In practice, the training data must contain every type of defect and impurity that matters, and a random part of the automatically accepted objects should always be inspected.

## Generative augmentation with few labels

«P.gen»

«fig(12,'Effect of artificial feature vectors when 3 to 50 kernels per class are labelled. Left: mean balanced accuracy over 30 random choices of the labelled kernels. Right: difference from training without augmentation, with 95% intervals over the same choices',6.3)»

«T.gen»

## Generated kernel images

«P.pix»

«fig(13,'Real training images reduced to 32 pixels (left) and images generated by the class-conditional diffusion model (right)',6.3)»

«T.pix»

## Lot-level estimates and decisions

Table 14 gives the errors of three estimates of the sound share. The plain count underestimates it by about 0.2 percentage points when most kernels are sound, because a few healthy kernels are called discoloured. For lots with 99% sound kernels and a sample of 400, its root mean square error is «f'{100*LOT["SymFuse|99% sound|400"]["rmse"]["count"]:.2f}'» points.

«T.lots»

Correction with the confusion matrix removes nearly all of the bias («mn(f'{100*LOT["SymFuse|99% sound|400"]["bias"]["adjusted"]:.2f}')» points in the same case) but does not lower the error («f'{100*LOT["SymFuse|99% sound|400"]["rmse"]["adjusted"]:.2f}'» points), and for most compositions it is slightly worse than the plain count. The reason is simple. With only a handful of errors, the error rates themselves are poorly known, and their uncertainty is passed on to the estimate. The correction becomes useful for the weaker random forest in lots of high quality, where it lowers the error from «f'{100*LOT["Random forest|99% sound|400"]["rmse"]["count"]:.2f}'» to «f'{100*LOT["Random forest|99% sound|400"]["rmse"]["adjusted"]:.2f}'» points. The prior-shift estimate has the lowest error in lots with 95% to 99% sound kernels, but it overestimates quality in poor lots, by «f'{100*LOT["SymFuse|70% sound|400"]["bias"]["em"]:.1f}'» points at 70% sound. An optimistic error is undesirable in quality control. We therefore recommend the plain count, together with its interval, whenever the classifier makes fewer than about 1% errors.

Coverage of the 95% interval lies between «pc(min(LOT[k]['cover']['count'] for k in LOT if 'Sym' in k))» and «pc(max(LOT[k]['cover']['count'] for k in LOT if 'Sym' in k))» for the plain count. It is lowest for large samples of very good lots, because the interval shrinks with the sample while the small bias remains.

Fig. 14 translates the estimates into decisions with a limit of 95%. No lot with 99% or 98% sound kernels was rejected, and no lot with 90% or 70% was accepted. The sample size decides how often the result is inconclusive. With 100 objects, «pc(LOT['SymFuse|99% sound|100']['decision']['count'][2],0)» of the lots with 99% sound kernels need more sampling; with 400 objects, only «pc(LOT['SymFuse|99% sound|400']['decision']['count'][2],0)». A lot exactly at the limit remains undecided in about 95% of the cases at any size, as it should.

«fig(14,'Decisions for simulated lots with a limit of 95% sound kernels, by true share of sound kernels (rows) and sample size. Each bar summarises 1,000 simulated lots. Numbers below 12% are not printed',6.3)»

## How many kernels are needed

The simulations use fixed sample sizes. In practice, the sample size has to be chosen before the kernels are counted. Because the acceptance rule of Section 4.6 rests on the binomial distribution, the probability of acceptance can be computed exactly. We include the errors of SymFuse: a sound kernel is called defective with probability «pc(PL['e1'],2)», and a defective object is called sound with probability «pc(PL['e2'],2)».

Fig. 19 shows the result, and Table 25 lists the sample sizes that lead to acceptance in at least 90% of the cases. For a limit of 95%, a lot with 99% sound kernels needs «PL['need']['0.95|0.99|symfuse']» kernels, and a lot with 97% needs «f'{PL["need"]["0.95|0.97|symfuse"]:,}'». For a limit of 98%, which is the value used for pure seed in certification, a lot with 99.5% sound kernels already needs «f'{PL["need"]["0.98|0.995|symfuse"]:,}'» kernels.

«fig(19,'Probability that a lot is accepted, by true share of sound kernels and sample size, including the errors of SymFuse. Left: limit 95%. Right: limit 98%. The dashed line marks the limit. The probability of accepting a lot at the limit stays below 2.5%',6.1)»

«T.plan»

Two lessons follow. First, small samples cannot support strict limits, no matter how good the classifier is. With 400 kernels and a limit of 98%, a lot with 99% sound kernels is rarely accepted. Second, classification errors have a price even when they are rare. At the stricter limit, they raise the required sample for a lot with 99% sound kernels from «f'{PL["need"]["0.98|0.99|perfect"]:,}'» to «f'{PL["need"]["0.98|0.99|symfuse"]:,}'» kernels. Automatic imaging makes samples of this size affordable, which may be its largest advantage over inspection by eye. The calculation assumes that the sample was drawn at random from the lot and that the error rates measured here apply to it.

## Blind test of the multimodal LLM

The LLM labelled «round(160*LLM['acc'])» of 160 objects correctly («pc(LLM['acc'])», 95% interval «pc(LLM['ci'][0])» to «pc(LLM['ci'][1])»). Table 15 and Fig. 15 compare this with models evaluated on the same objects. SymFuse is correct for «pc(np.mean([x['acc'] for x in LLM['vs']['SymFuse (proposed)']]))» on average. The difference is not significant in any repetition (exact McNemar test, *p* ≥ «f'{min(x["p"] for x in LLM["vs"]["SymFuse (proposed)"]):.2f}'»). With 160 objects, however, the test could only have detected a large difference, so the result does not prove that the two are equal.

«fig(15,'Accuracy on the 160 blind-test objects. The LLM bar is a Wilson interval. The bottom bar covers 95% of 200 linear heads trained on seven random objects per class',5.8)»

«T.llm»

The fair comparison is with a model that has seen the same number of examples. A linear head on MobileNetV3-Large features trained on seven objects per class is correct for «pc(LLM['seven']['mean'])» on average, and the LLM was better than «pc(LLM['seven']['better'],1)» of the 200 such heads. For a laboratory without labelled images, a multimodal LLM is thus a serious starting point for this task. Once a few hundred kernels are labelled, a small dedicated model is at least as accurate and needs milliseconds per image.

The confidence statements of the LLM were informative. It marked «LLM['low_n']» objects as uncertain. It was correct for «pc(LLM['low_acc'],0)» of these and for «pc(LLM['high_acc'],1)» of the others. Three of its four errors were among the marked objects. The errors differ in kind from those of SymFuse (Fig. 16): the LLM mistook a pale, shrivelled kernel labelled healthy for a broken one, and a kernel fragment for foreign matter. Only one object was wrong for both. This suggests that the LLM could help as a second reader, although the overlap was too small to test this. Of the four blind-test objects for which SymFuse was least certain (highest probability below 0.90 in at least one repetition), the LLM labelled three correctly.

## LLM lot reports and their verification

All twelve reports passed the verifier (Appendix A). They contain «f'{REP["words"]:.0f}'» words on average. This shows that a capable LLM can write from a record without adding facts. It says little about the verifier, because nothing was wrong. We therefore altered the reports on purpose in six ways, with 72 altered reports per type (Table 16, Fig. 17).

«fig(17,'Share of deliberately altered reports that were detected by the full verifier and by a check of numbers alone',5.7)»

«T.ver»

The full verifier found every swapped class name, every changed decision, every missing interval and every unsupported claim that used a listed term. It found «pc(REP['detect']['Changed digit|Full verifier'])» of the changed digits. The missed cases are digits whose new value happens to occur elsewhere in the record. A check that only asks whether each number exists in the record found «pc(REP['detect']['Changed digit|Number check only'])» of the changed digits and nothing else, which shows that such a check is not sufficient.

The last row of Table 16 is the most important one. Unsupported claims in *other* wording, such as "Farmers can expect an even stand in the field" or "The dark kernels were caused by rain at harvest", were never detected. A list of terms cannot anticipate every way to say something unfounded. The safe design is therefore the opposite one: allow only sentence types that are known to be permitted, or let a person approve the text. We regard the verifier as a protection of numbers and decisions, not of free text.

## Computational cost

Table 17 lists the cost on two processor cores. Feature extraction dominates. MobileNetV3-Large needs about «f'{R["cost"]["MobileNetV3-L"]["ms"]:.0f}'» ms per view, or about «f'{2*R["cost"]["MobileNetV3-L"]["ms"]/1000*400:.0f}'» seconds for a sample of 400 objects with two views. All five encoders together need «f'{2*sum(v["ms"] for v in R["cost"].values())/1000*400/60:.0f}'» minutes for the same sample. Given the small difference in accuracy, the single small encoder is the practical choice where time matters, and SymFuse where well-calibrated probabilities matter.

«T.cost»
