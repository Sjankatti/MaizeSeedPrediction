# Introduction

Maize is the leading cereal by production volume and is expected to become the most widely grown and traded crop within the coming decade [[c:erenstein]]. A large part of each harvest is judged by eye before it is planted, stored or sold. An inspector spreads a sample on a table and separates sound kernels from discoloured kernels, broken kernels and foreign matter such as stones and soil. The shares of these groups decide whether a seed lot can be certified and what a grain lot is worth. In India, for example, certified maize seed must contain at least 98% pure seed and at most 2% inert matter, and at least 90% of the seed must germinate [[c:imscs]].

Manual inspection is slow, and it depends on the person doing it. Deep learning is an obvious candidate for the visual part of this work. Several studies report 91% to 97% accuracy on images of maize kernels [[c:nagar,lu,alkanan,song,slotmaize]], and public image collections now make such studies easy to repeat [[c:grainset,oodgrain,efficientmaize]]. Generative artificial intelligence adds two further options. Diffusion models can create artificial training examples when labelled kernels are scarce [[c:ddpm,trabucco]]. Multimodal large language models (LLMs) can look at an image and name what they see without task-specific training, and they can also write a report that a seed officer can read [[c:ageval,roumeliotis]].

Three questions stand between these results and a tool that an inspector could trust.

**Does the classifier look at the kernel?** Images of single kernels are cropped from larger scans in which many objects of the same class lie side by side. A crop may therefore contain part of a neighbour, a background with a typical brightness, or a typical size. Each of these can reveal the class. Models that learn such cues score well on the benchmark and fail elsewhere, a problem known as shortcut learning [[c:geirhos]]. In plant pathology, a model given only eight background pixels reached 49.0% accuracy on a 38-class benchmark where guessing gives 2.6% [[c:noyan]]. We know of no comparable audit for single-kernel maize images.

**What does generative AI add?** Generated training images and LLM predictions are often shown to be possible. They are less often compared with cheap alternatives, such as adding noise to features or training a linear classifier on the same few labelled kernels that the LLM has seen.

**Can the output be used for a decision?** An inspector does not need a class label for each image alone. The inspector needs the share of sound kernels in the lot, a statement of how certain that share is, a short list of kernels to check by hand, and a report without invented facts.

This paper studies the three questions together on an open collection of 1,300 kernels and particles, each photographed from two sides. We call the resulting framework *KernelSage*. The contributions are as follows.

1. **A shortcut audit for single-kernel images.** We measure how much of the class can be read from neighbours, background level, crop size and outline, without showing the classifier the surface of the kernel. We then show how performance changes when these cues are removed.
2. **SymFuse, a small dual-view classifier.** It combines the two sides of a kernel in a way that does not depend on their order, and blends five pretrained encoders with regularised weights. It needs no graphics processor. We report where it improves on simpler choices and where it does not.
3. **A controlled test of generative augmentation.** A diffusion model in feature space is compared with noise, interpolation and a Gaussian model for 3 to 50 labelled kernels per class. A small pixel-space diffusion model is tested separately.
4. **A blind test of a multimodal LLM.** The LLM labels 160 kernels before the key is opened. Its accuracy is compared with that of deep models on the same kernels, including a model that has seen the same number of labelled examples.
5. **Lot-level output with checks.** Class-conditional conformal prediction selects kernels for manual inspection, the share of sound kernels is reported with an interval, and LLM-written lot reports pass a rule-based verifier. The verifier itself is tested with injected errors.

All numbers come from experiments run for this paper on public data. Negative results are reported next to positive ones. The study concerns *visual* quality only. It does not measure germination, vigour, moisture, genetic purity or toxins.

Section 2 reviews related work. Section 3 describes the data and the possible shortcuts. Section 4 presents the method, and Section 5 the experimental protocol. Section 6 reports the results, Section 7 discusses them, and Section 8 concludes. Appendices A to F give the lot reports, the instructions given to the LLM, all settings, a reproducibility checklist, all answers of the blind test and additional results.

# Related work

## Image-based assessment of maize kernels

Work on maize kernels follows three lines. The first concerns visible defects, which is also our subject. Nagar et al. [[c:nagar]] built an automated seed testing system with a dataset of 17,802 images in four classes (broken, discoloured, pure and silk-cut) and used a generative adversarial network and active learning to reduce the labelling effort. They report up to 91.6% accuracy for physical purity testing. Later studies used the same or a similar collection with lighter networks. Lu et al. [[c:lu]] modified ShuffleNetV2 and reported 96.28%, and Alkanan and Gulzar [[c:alkanan]] extended MobileNetV2 and reported about 96% accuracy on 21,662 images. Song et al. [[c:song]] improved an Inception-ResNet network and reported 96.03%. Li et al. [[c:lichao]] added an attention module to a lightweight network. Erukude et al. [[c:cornvit]] proposed a three-stage transformer for purity, shape and embryo orientation, and relabelled a public corn seed collection by hand before using it.

The second line identifies varieties. Xu et al. [[c:xuvar]] compared eight networks on 8,080 kernels of five varieties and reached 99.70% with a modified ResNet. Li et al. [[c:livar]] used 5,877 images of six varieties. Cömert et al. [[c:slotmaize]] combined convolution, slot attention and recurrent layers and reported 96.97% and 92.30% on two public datasets.

The third line predicts germination, viability or vigour. These properties are only partly visible, so many studies use hyperspectral cameras. Fan et al. [[c:fanvia]] separated viable from non-viable maize seed with 90.67% accuracy, and Xu et al. [[c:xuvigor]] reported accuracies above 70% for vigour levels. Xu et al. [[c:xudefect]] applied the same technology to defects. With ordinary colour images, Nehoshtan et al. [[c:nehoshtan]] predicted germination for several crops, and Genze et al. [[c:genze]] detected germinated seeds, maize included. Chen et al. [[c:chengerm]] released colour images of maize seed under six germination conditions. A recent review covers deep learning for seed phenotyping in general [[c:jin]].

Table 1 summarises the studies on visible quality. The scores come from different images, classes and data splits. They describe the state of the field and cannot be ranked against each other or against our results.

«T.lit»

## Open image collections of maize kernels

GrainSet [[c:grainset]] contains more than 350,000 single-kernel images of four cereals with labels from experienced inspectors. Its maize part has about 19,000 kernels imaged from above and below. OOD-GrainSet [[c:oodgrain]] extends the same line of work to anomaly detection with 220,000 images of wheat and maize. EfficientMaize [[c:efficientmaize]] offers 4,846 phone images of three Ghanaian varieties labelled good or bad, together with 28,910 augmented copies. A dataset of white maize kernels with visible defects was published in 2026 [[c:whitemaize]]. The collection used here is a public GitHub repository with four classes and two views per kernel [[c:prajapathi]]; Section 3 describes it.

Augmented copies need care. If copies are made before the data are divided, near-identical images fall into the training part and the test part. The same happens when two photographs of one kernel are separated. This is a form of data leakage, an error found in many fields that use machine learning [[c:kapoor,vandewiele]].

## Shortcuts and bias in agricultural images

Geirhos et al. [[c:geirhos]] define shortcuts as decision rules that work on a benchmark and fail under more demanding conditions. Noyan [[c:noyan]] demonstrated the problem for PlantVillage, the most used plant disease collection, by training on a few background pixels only. The usual remedies are to remove the background, to test on images from another source, and to train on inputs from which the object has been deleted. We use the first and third remedy. The second needs an independent collection with the same classes, which we could not obtain (Section 7.5).

## Generative models for training data

Diffusion models learn to reverse a gradual noising process [[c:ddpm]]. Refinements concern the noise schedule [[c:nichol]], faster sampling [[c:ddim]] and guidance towards a class [[c:cfg]]. He et al. [[c:hesyn]] studied when images from text-to-image models help recognition and found benefits mainly when real data are scarce. Trabucco et al. [[c:trabucco]] edited real images with a pretrained diffusion model and improved few-shot classification, also for a weed recognition task. In plant disease recognition, Muhammad et al. [[c:muhammad]] used diffusion models for data augmentation. The older alternative is to interpolate between neighbours in feature space, as in SMOTE [[c:smote]]. Simple alternatives of this kind are missing from many comparisons, which makes it hard to see what the generative model contributes.

## Large language models in agriculture

AgEval [[c:ageval]] tested multimodal LLMs on twelve plant stress tasks. The best model improved from an F1 score of 46.24% without examples to 73.37% with eight examples. Roumeliotis et al. [[c:roumeliotis]] fine-tuned GPT-4o on leaf images and obtained slightly better accuracy than ResNet-50, whereas the version without fine-tuning was much weaker. Ranario and Earles [[c:ranario]] compared vision-language models with a supervised detector on 27 agricultural datasets and concluded that the former cannot yet replace the latter without training. These studies concern leaves, pests and weeds. We found no published blind test of a multimodal LLM on single maize kernels.

LLMs also write text, and the text can contain statements that the input does not support. Such hallucinations are well documented [[c:ji]]. For agricultural advice, retrieval from trusted documents is one proposed safeguard [[c:agriregion]]. For a lot report the situation is simpler. All facts are in a small record, so each statement can be checked by rules.

## Transfer learning and several views

Networks trained on general photographs provide features that transfer well to small collections, and most of the studies in Table 1 start from such weights. The usual next step is to fine-tune the network on the new images. This is costly, and with a small collection it is not obvious that it helps. A linear classifier on fixed features is the simplest alternative and is rarely reported. We therefore include both.

Multiple views of one object are common in grain inspection devices, since a defect may be visible on one side only. The GrainSet device, for example, records both sides [[c:grainset]]. The views can be combined at the level of images, features or scores. If the order of the views has no meaning, the combination should be symmetric, a principle that has been worked out for sets of any size [[c:deepsets]]. We compare several symmetric combinations in Section 6.3.

## Uncertainty and counting

Conformal prediction converts classifier scores into sets of classes that contain the true class with a chosen probability [[c:angelo]]. The class-conditional form gives this property for each class separately [[c:vovk]]. Counting is a second and often overlooked problem. When a classifier with known error rates is used to estimate how common a class is, the plain count is biased. Epidemiologists correct the count with the sensitivity and specificity of the test [[c:rogan]]. In machine learning the task is called quantification [[c:forman]], and an iterative procedure for shifted class proportions is available [[c:saerens]]. We apply these ideas to seed lots and test whether the correction is worthwhile.

## Research gap

Four gaps remain. Published maize studies do not report how much of the class can be inferred without seeing the kernel. The handling of several views of one kernel is rarely stated. Generative augmentation and LLM predictions are seldom compared with simple methods that use the same labels. Finally, most studies stop at per-image accuracy and leave the lot-level decision open. This paper addresses all four.

# Materials

## Scope and terms

We use *kernel* for a maize caryopsis and *object* when foreign matter is included. A *view* is one image of one side. The four classes are healthy, discoloured, broken and foreign matter. We call a healthy kernel *sound*. The *visual sound share* of a lot is the number of sound kernels divided by the number of all objects in the sample.

This quantity is related to the pure seed percentage used in certification, but it is not the same. Certification works with weights, not counts. In addition, seed testing rules treat a broken piece larger than half of the original seed as pure seed [[c:purity]]. The images carry no weight and no reference size, so neither rule can be applied to them. For this reason the lot experiments use an illustrative limit of 95% by count and do not claim to reproduce a certification test.

## Source and composition

The data come from the repository of Prajapathi [[c:prajapathi]], downloaded from GitHub on 25 December 2026 (commit a9ada96), which contains 2,600 PNG files. Each of the 1,300 objects has a front and a back view. Table 2 gives the composition.

«T.data»

The files of the foreign matter class carry names that begin with `Grainset_maize`. We compared these names with the official file lists of GrainSet [[c:grainset]]. All 300 objects appear there with the label *impurity*, and together they form the complete impurity class of the official GrainSet test part. The origin and the labels of this class are therefore confirmed. According to its authors, GrainSet was recorded with a device that has two cameras, one above and one below a transparent plate, at about 860 dots per inch, and its labels were confirmed by at least two inspectors [[c:grainset]]. The other three classes have been renamed in the repository. Their appearance is consistent with the same device, but the repository does not document their origin, and we treat it as unverified. The discoloured class consists of two numbering groups of 200 kernels each (`discolored_00…` and `discolored_10…`). This turns out to matter in Section 6.7.

Figure 2 shows examples. Healthy kernels are yellow to orange with a pale germ area. Discoloured kernels are darkened in part or completely, and some show blue-grey mould. Broken kernels expose the white endosperm. Foreign matter consists mostly of small lumps of soil or stone.

«fig(2,'Examples of the four classes. Each pair shows the front and the back view of one object. All crops are padded to a square and scaled to the same size, so relative size is not visible. Images: repository of Prajapathi [[c:prajapathi]]; foreign matter originally from GrainSet [[c:grainset]]',6.3)»

## Checks before modelling

Four checks were made on the raw files. First, every front view has a matching back view. Second, no two files are identical. Third, we searched for near-duplicates between different objects. Using the cosine similarity of ResNet-50 features, averaged over the two views, only «R['neardup']['0.97']» pair of objects exceeds 0.97 and none exceeds 0.98. The corpus therefore does not contain augmented copies of the kind discussed in Section 2.2. Fourth, we compared crop sizes (Fig. 3). The median crop of a healthy kernel measures 352 × 466 pixels, and that of a foreign particle 110 × 131 pixels. After scaling to a common size, particles are consequently more blurred than kernels, and a classifier could recognise the class from blur alone.

«fig(3,'Width and height of the original crops for each class (coloured) against all other crops (grey). Foreign particles are much smaller than kernels, which creates a size cue and, after rescaling, a blur cue',6.0)»

## Possible shortcuts

Inspection of the images suggested five routes by which the class could leak into a crop:

- **View leakage.** The two views of one kernel share colour and shape. If they are separated between training and test, the test is easier than it should be.
- **Neighbours.** «pc(np.mean([c*n for c,n in zip(CTX['has'],[400,400,200,300])])*4/1300,0)» of the objects show part of another object at the edge of at least one crop (Fig. 4). Objects of one class appear to have been scanned together, so the neighbour usually has the same class. File names cannot show this. The GrainSet names contain a time stamp, but two objects with the same time stamp share their class in 31.9% of the pairs, the rate expected by chance (31.9%). The time stamps of the released files thus do not identify the scan, and only the images reveal the grouping.
- **Background level.** The background is nearly black, but its exact level differs between scans.
- **Size and blur**, as described above.
- **Outline.** The outline of a kernel is a legitimate cue for breakage. For the other classes it reflects size and handling as much as quality.

«fig(4,'Separation of a crop into the central object and its neighbours. Top: crop as distributed. Middle: central object on pure black. Bottom: neighbours only. Objects that touch the central object are not always separated, as the foreign matter example shows',5.6)»

## Preprocessing

Each crop is padded with black to a square and scaled to 224 × 224 pixels. For the audit, the central object is found by Otsu thresholding [[c:otsu]] of the smoothed brightness, morphological opening, and selection of the connected component that covers most of the image centre. The resulting mask is widened by four pixels. Everything outside can then be set to exactly zero, which removes neighbours and background level together. We call these images *isolated*. The segmentation uses no class information.

# The KernelSage framework

## Overview

Fig. 1 shows the framework. Two views of each object enter five pretrained image encoders. SymFuse combines the views and the encoders into four class probabilities. Conformal prediction then decides which objects need an inspector. The predictions of all objects in a sample give an estimate of the visual sound share with an interval. An LLM turns the lot record into a short report, and a verifier compares the report with the record. A second generative component, a diffusion model in feature space, can add artificial training examples when few labelled kernels exist. A multimodal LLM can act as an independent second reader of images.

«fig(1,'Overview of KernelSage. Grey: data handling. Orange: shortcut audit. Blue: discriminative deep learning. Green: generative AI. The LLM reader is optional and was evaluated separately',6.3)»

Table 3 lists the symbols.

«T.sym»

## Image encoders

Let $x_i=(x_{i1},x_{i2})$ be the two views of object $i$ and $y_i\in\{1,\dots,C\}$ its class, with $C=4$. Encoder $m$ maps a view to a feature vector

«E(r'h_{iv}^{(m)}=\phi_m(x_{iv})\in\mathbb{R}^{d_m},\qquad v\in\{1,2\},\quad m=1,\dots,M')»

We use $M=5$ encoders that were trained on ImageNet [[c:imagenet]] and are kept unchanged: ResNet-50 [[c:resnet]], MobileNetV3-Large [[c:mobilenetv3]], EfficientNet-B0 [[c:efficientnet]], EfficientNetV2-B0 [[c:efficientnetv2]] and the Swin-T transformer [[c:swin]]. Table 4 gives their size and speed. Fixed encoders have two advantages here. Features are computed once, which makes repeated cross-validation affordable, and no encoder weight can adapt to a peculiarity of the test images.

«T.enc»

## Order-free fusion of two views

Which side of a kernel is called front and which back depends on how the kernel fell on the plate. The classifier should therefore give the same result when the views are exchanged. A function of two inputs has this property if it depends on them only through symmetric terms [[c:deepsets]]. We use the mean and the absolute difference:

«E(r'z_i^{(m)}=\left[\tfrac{1}{2}\left(h_{i1}^{(m)}+h_{i2}^{(m)}\right)\;;\;\left|h_{i1}^{(m)}-h_{i2}^{(m)}\right|\right]\in\mathbb{R}^{2d_m}')»

The mean describes what the two sides have in common. The difference is large when a defect is visible on one side only, for example mould on the germ side. For two scalar features the pair (mean, absolute difference) determines both values up to their order, so no information other than the order is lost for a single feature.

## Linear heads and regularised blend

Each encoder has its own multinomial logistic regression on standardised features $\tilde z$:

«E(r'p_c^{(m)}(x_i)=\frac{\exp\left(w_c^{(m)\top}\tilde z_i^{(m)}+b_c^{(m)}\right)}{\sum_{k=1}^{C}\exp\left(w_k^{(m)\top}\tilde z_i^{(m)}+b_k^{(m)}\right)}')»

The heads minimise the cross-entropy with a squared penalty on the weights:

«E(r'\min_{W,b}\;-\sum_{i}\log p_{y_i}^{(m)}(x_i)+\frac{1}{2\lambda}\lVert W\rVert_F^2,\qquad \lambda=0.01')»

SymFuse blends the $M$ heads on the logarithmic scale:

«E(r'p_c(x_i)=\frac{\prod_{m}p_c^{(m)}(x_i)^{\alpha_m}}{\sum_{k}\prod_{m}p_k^{(m)}(x_i)^{\alpha_m}}')»

The weights $\alpha_m$ are fitted on out-of-fold predictions within the training part, as in stacking [[c:wolpert]]:

«E(r'\min_{0\leq\alpha_m\leq4}\;-\frac{1}{n}\sum_{i=1}^{n}\log p_{y_i}(x_i;\alpha)+\frac{\kappa}{2n}\sum_{m=1}^{M}\left(\alpha_m-\frac{1}{M}\right)^2,\qquad \kappa=20')»

The first term is a negative log-likelihood that is convex in $\alpha$, and the second is strictly convex, so the solution is unique. The penalty pulls the weights towards an equal blend and loses influence as $n$ grows. The weights need not sum to one. A sum above one sharpens the probabilities and a sum below one softens them, so the blend also acts as a temperature correction [[c:guo]]. Algorithm 1 lists the steps.

«algo(1,'SymFuse training and prediction',['Input: training objects with two views and labels; encoders $\\phi_1,\\dots,\\phi_M$; penalty $\\kappa$.','For each encoder, compute $h_{i1}$ and $h_{i2}$ once and form the order-free vector $z_i$ (Eq. 2).','Divide the training objects into five inner folds. Both views of an object stay in the same fold.','For each inner fold and encoder, fit a linear head on the other four folds and predict the held-out fold.','Fit the blend weights $\\alpha$ on all out-of-fold predictions (Eq. 6).','Refit each linear head on the complete training part.','To predict a new object, compute $z$, apply the $M$ heads and blend them with $\\alpha$ (Eq. 5).'])»

Three properties follow directly from the construction.

*Order invariance.* Exchanging the two views leaves both parts of Eq. 2 unchanged, because $a+b=b+a$ and $|a-b|=|b-a|$. All later steps use the views only through $z_i$. The class probabilities are therefore identical for both orders, for any encoder and any weights. No training data are needed to teach the model this symmetry.

*Unique weights.* Write $\ell_{ic}=\sum_m\alpha_m\log p_c^{(m)}(x_i)$. The negative log-likelihood of Eq. 6 equals $\log\sum_c\exp(\ell_{ic})-\ell_{iy_i}$, averaged over $i$. A log-sum-exp function of terms that are linear in $\alpha$ is convex, and subtracting a linear term preserves convexity. The penalty has the Hessian $(\kappa/n)I$, which is positive definite. The objective is thus strictly convex on a closed box and has exactly one minimiser. The result does not depend on a starting point or a random seed.

*Limits.* For $\kappa\to\infty$ the weights approach $1/M$ and SymFuse becomes the equal blend. For $\kappa\to0$ it becomes unrestricted stacking. If the encoders are equally good and their errors are strongly related, the likelihood is nearly flat along directions that move weight from one encoder to another, and the penalty decides. This is the situation in our data, where all encoders are close to the ceiling.

## Conformal referral

A prediction should be automatic only when the evidence is clear. For each training object, let $s_i=1-p_{y_i}(x_i)$ be its out-of-fold nonconformity score. For class $c$ with $n_c$ training objects and error level $\delta$, the threshold is the corrected empirical quantile

«E(r'\hat q_c=s_{(k_c)}\;\text{ among }\{s_i:y_i=c\},\qquad k_c=\left\lceil(n_c+1)(1-\delta)\right\rceil')»

The prediction set of a new object is

«E(r'\Gamma(x)=\left\{c:\;1-p_c(x)\leq\hat q_c\right\}')»

An object is accepted automatically if $\Gamma(x)$ holds exactly one class. It is referred to an inspector if the set is empty or holds several classes. With a separate calibration set, class-conditional sets contain the true class with probability at least $1-\delta$ for every class [[c:vovk]]. We calibrate on out-of-fold scores to avoid setting objects aside. The formal guarantee then holds only approximately, and we therefore report the coverage that was observed.

## Lot-level estimate

A sample of $N$ objects gives counts $n_1,\dots,n_C$ of predicted classes. The direct estimate of the visual sound share $\theta$ is $\hat\theta=n_1/N$, with the exact binomial interval of Clopper and Pearson [[c:clopper]]:

«E(r'\left[B\left(\tfrac{\alpha}{2};n_1,N-n_1+1\right),\;B\left(1-\tfrac{\alpha}{2};n_1+1,N-n_1\right)\right]')»

where $B(q;a,b)$ is the $q$ quantile of the beta distribution. Classification errors bias this estimate. Let $K_{cj}$ be the probability that an object of class $c$ is predicted as class $j$. The predicted shares then satisfy

«E(r'\Pr(\hat y=j)=\sum_{c=1}^{C}\pi_c K_{cj}')»

and the composition $\pi$ can be recovered by maximum likelihood with the expectation-maximisation update

«E(r'\pi_c\leftarrow\sum_{j=1}^{C}\frac{n_j}{N}\,\frac{\pi_c K_{cj}}{\sum_{k}\pi_k K_{kj}}')»

This is the multi-class form of the correction of Rogan and Gladen [[c:rogan]]. We call it the *confusion-corrected* estimate. A second option uses the probabilities instead of the counts and adapts the class proportions iteratively, starting from the training proportions $\pi^{0}$ [[c:saerens]]:

«E(r'\pi_c\leftarrow\frac{1}{N}\sum_{i=1}^{N}\frac{p_c(x_i)\,\pi_c/\pi_c^{0}}{\sum_{k}p_k(x_i)\,\pi_k/\pi_k^{0}}')»

We call it the *prior-shift* estimate. The decision rule compares the interval $[\ell,u]$ of $\theta$ with a limit $\tau$: accept if $\ell\geq\tau$, reject if $u<\tau$, and otherwise sample more kernels. Algorithm 2 describes the complete lot procedure.

«algo(2,'Lot assessment with KernelSage',['Image both sides of $N$ objects and isolate each object on black.','Compute class probabilities with SymFuse (Algorithm 1).','Refer every object whose conformal set does not hold exactly one class (Eq. 8). Replace its predicted class by the class given by the inspector.','Count the classes and compute the sound share with its interval (Eq. 9).','Accept, reject or request more kernels by comparing the interval with the limit $\\tau$.','Write the counts, shares, interval, referrals and decision to the lot record.','Let the LLM write a report from the record only. Release the report if the verifier finds no violation; otherwise use a fixed template.'])»

## Diffusion model in feature space

Suppose only $k$ labelled kernels per class exist. Generating full images from so few examples is not realistic without a large pretrained generator. Generating *features* is far easier, because the encoder has already removed most irrelevant variation. The feature vectors $z$ of the labelled kernels are standardised and projected onto their principal components, giving $u\in\mathbb{R}^{r}$ with $r=\min(4k-1,64)$. A diffusion model [[c:ddpm]] adds noise to $u$ in $T$ steps,

«E(r'q(u_t\mid u_0)=\mathcal{N}\left(\sqrt{\bar\alpha_t}\,u_0,\;(1-\bar\alpha_t)I\right)')»

with a cosine schedule for $\bar\alpha_t$ [[c:nichol]], and trains a small network to predict the noise given the step and the class:

«E(r'\mathcal{L}_{\mathrm{diff}}=\mathbb{E}_{u_0,c,t,\epsilon}\left\lVert\epsilon-\epsilon_\omega\left(\sqrt{\bar\alpha_t}\,u_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\;t,\;c\right)\right\rVert^2')»

Sampling starts from noise and applies the learned reverse steps. We draw 200 artificial vectors per class. The classifier is then trained on real and artificial vectors, and the artificial ones receive the same total weight as the real ones. Three cheap alternatives produce the same number of vectors: Gaussian noise added to real vectors, SMOTE interpolation [[c:smote]], and a Gaussian distribution per class with a shared, shrunk covariance matrix.

## Diffusion model in pixel space

To see what a diffusion model learns about kernels themselves, we also train a small class-conditional U-Net on images of 32 × 32 pixels. It uses classifier-free guidance [[c:cfg]] and 50 deterministic sampling steps [[c:ddim]]. Only the training part of one fold is used. The generated images are judged by a classifier that is trained on them and tested on real kernels, by a Fréchet distance between feature distributions [[c:fid]], and by the distance to the nearest training image, which would be small if the model copied its training data.

## Multimodal LLM as a blind reader

The LLM under test is Claude Opus 5.6 (Anthropic). It received contact sheets of 20 numbered objects with both views and was asked to assign one of the four classes to every number, and to mark uncertain cases. File names and labels were not shown. Section 5.4 describes the protocol, and Appendix B gives the instructions.

## Grounded lot reports and verifier

The lot record is a small structured file with the number of kernels, the count and percentage of each class, the interval, the limit, the number of referred kernels and the decision. The LLM writes a report of about 65 words from this record. The decision is made by the rule in Section 4.6 and never by the LLM.

The verifier applies five rules without any language model:

- **Number rule.** Every number in the text must occur in the record.
- **Binding rule.** A count and percentage stated for a class must be those of that class.
- **Decision rule.** The sentence that states the decision must agree with the record and name one decision only.
- **Scope rule.** A sentence that contains a listed term outside the scope of the images (germination, vigour, viability, moisture, toxins, genetics, yield, storage and similar) must state that the property was *not* tested.
- **Required content.** The interval, the referral count and a statement of the limits must be present.

If any rule is violated, the report is withheld and a template is used.

# Experimental protocol

## Division of the data

The main experiments use five-fold cross-validation at the level of the *object*, stratified by class. Both views of an object are always in the same fold. The division is repeated three times with different seeds. Every object is thus tested three times by models that never saw it. All fitted quantities (standardisation, linear heads, blend weights and conformal thresholds) use the training part of the respective fold only.

## Comparisons

- *Handcrafted features.* 54 values per view describe shape (area, circularity, solidity, elongation, seven Hu moments [[c:hu]]), colour (mean, standard deviation and three percentiles of HSV and CIELAB channels), brightness and sharpness, and local binary patterns [[c:lbp]]. They are fused as in Eq. 2 and classified by a random forest [[c:breiman]] or a support vector machine [[c:svm]].
- *Single encoders.* Each encoder with a linear head.
- *Uniform blend.* All five heads with equal weights.
- *End-to-end training.* MobileNetV3-Large with the fusion of Eq. 2, trained at 160 × 160 pixels for five epochs, once from ImageNet weights and once from random weights, with flips and right-angle rotations.
- *SymFuse* on the crops as distributed and on isolated objects.

## Audit, robustness and ablation

In the audit, the same linear head is trained and tested on inputs from which the kernel, its surface or its surroundings have been removed. The background test uses a random forest on seven statistics of background pixels per view (mean and standard deviation per colour channel, and overall median). The size test uses only the four crop dimensions. For view leakage, a view-level classifier is evaluated once with random folds over images and once with folds over kernels.

Robustness is tested with nine changes to the images: rotation by a random angle, darker and brighter exposure, warm and cool light, conversion to grey, blur, sensor noise and strong JPEG compression. Each is tested in two ways, with a head trained on clean images and with a head trained on changed images. The first shows what happens when a camera changes without notice. The second shows whether the information is still present. Ablations remove one view, the difference term, or one encoder at a time.

Two further experiments test behaviour on objects that differ from the training data. In the first, one numbering group of the discoloured class is left out of training. In the second, a complete class is left out, and we count how many of its objects are referred to an inspector.

## Blind LLM test

The sample contained 40 objects per class, drawn at random and shuffled. The model gave its answers for all 160 objects, and the file with the answers was stored before the key was read for the first time. Three features of the protocol limit the interpretation:

1. The model was not naive. While auditing the data it had seen 28 labelled reference objects, seven per class. None of them was in the test sample. The test is therefore a test with seven examples per class, not a test without examples.
2. The model knew that the sample was balanced.
3. The test was carried out inside one assistant session. The exact settings of the service are not public, and a repetition may give slightly different answers.

To make the comparison fair, a linear head on MobileNetV3-Large features was trained on seven random objects per class outside the test sample and evaluated on the same 160 objects. This was repeated 200 times.

## Lot simulation

Lots with a true sound share of 99%, 98%, 95%, 90% and 70% were simulated by drawing 100, 400 or 1,000 objects from the held-out predictions. The remaining defects were divided between discoloured, broken and foreign matter in fixed proportions. In each of 1,000 repetitions, one half of the objects served to estimate the confusion matrix and the other half to fill the lot. The confusion-corrected interval takes the uncertainty of the confusion matrix into account by resampling.

## Measures and statistics

We report accuracy, recall per class, the macro-averaged F1 score, Cohen's kappa, the area under the ROC curve averaged over classes, the negative log-likelihood (NLL) and the expected calibration error (ECE) with ten bins:

«E(r'\mathrm{ECE}=\sum_{b=1}^{10}\frac{|S_b|}{n}\left|\mathrm{acc}(S_b)-\mathrm{conf}(S_b)\right|')»

Confidence intervals for accuracy come from 5,000 bootstrap samples of objects, using the mean correctness over the three repetitions. Differences between methods use the same samples in pairs. The *p* values are two-sided and are corrected with the method of Holm [[c:holm]] for the eight comparisons with SymFuse. The LLM is compared with each model by the exact McNemar test [[c:mcnemar]], and its accuracy has a Wilson interval [[c:wilson]]. Results of the few-label experiment are averages over 30 random choices of the labelled kernels, with paired *t* intervals.

## Implementation

The experiments used Python 3.13 with PyTorch [[c:pytorch]], timm [[c:timm]], scikit-learn [[c:sklearn]] and OpenCV on two processor cores without a graphics processor. Pretrained weights were taken from the timm and Swin releases. For the four timm files, the checksum in the file name was verified. Appendix C lists all settings.
