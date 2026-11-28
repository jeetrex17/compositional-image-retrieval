# The Compositional Reasoning Problem in Image Retrieval (2026)

*A detailed, problem-only explanation. No proposed models, architectures, fixes, implementation plans, or research roadmaps.*

**Scope:** This document explains what is going wrong in contemporary image retrieval, why these failures are difficult, why high scores on conventional benchmarks can be misleading, and how the problem relates to TREC AToMiC. The examples below are illustrative unless explicitly identified as results from a cited paper.

**Context:** October 2026. “Current” refers to the research landscape reflected in the sources at the end, not a claim that every model has every failure.

---

## 1. The problem in one sentence

An image retrieval system can find images containing **the right objects and concepts**, yet fail to find images where those objects have **the correct attributes, relationships, counts, actions, or meanings** required by the query.

That gap is central to **compositional reasoning in image retrieval**.

Consider a query:

> **A small red ball is inside a transparent blue box, while a large yellow ball is outside it.**

Four candidate images might show:

- **Image A:** A small red ball inside a transparent blue box; a large yellow ball outside. **Correct.**
- **Image B:** A small yellow ball inside the box; a large red ball outside. **Wrong attribute binding.**
- **Image C:** Both balls outside the box. **Wrong spatial relationships.**
- **Image D:** A red ball and a yellow ball near a blue box, but sizes and positions are ambiguous. **Partly relevant, not a confirmed match.**

All four images share many of the same visual concepts: *red, yellow, ball, blue, box*. A system that emphasizes broad similarity may find every one plausible. But only A satisfies the complete description.

The critical question is not simply **“Are the same things mentioned or visible?”** It is **“Do these things stand in precisely the relationships described by the query?”**

---

## 2. Why ordinary image retrieval can look impressive while still failing

Many everyday searches are coarse-grained:

- “golden retriever on a beach”
- “old stone bridge”
- “red running shoes”
- “microscope photograph of a cell”

For these queries, it can be enough for the system to recognize a handful of strongly associated concepts. There may be hundreds of clearly acceptable images. Good semantic representations are genuinely useful here.

Now make the requests more exact:

- “The **dog is to the left of** its owner, not the right.”
- “The bridge has **two supporting towers and three visible arches**.”
- “The **laces** are red, but the shoes themselves are black.”
- “The cell image shows **a nucleus inside the cell membrane, with two labeled structures outside the nucleus**.”

The topic barely changes, but the information requirement becomes much stricter. The image must satisfy a *combination of conditions*. The difference between a right result and a wrong result may be one swapped attribute, one reversed relation, or one missing object.

That is why excellent performance on generic image–text matching does not, by itself, establish reliable compositional understanding.

## 3. What “composition” actually means

A complex image description contains **parts** and **connections between the parts**.

### 3.1 Objects

A query might mention *a woman, a bicycle, a traffic light, and a dog*. The system must distinguish those entities and not confuse one with another.

### 3.2 Attributes

Each object might have properties: *red bicycle, green traffic light, black dog*. Merely identifying all the colors and objects is insufficient. **The colors must belong to the correct objects.**

### 3.3 Relations

Objects can stand in spatial or semantic relationships:

- left of / right of
- above / below
- in front of / behind
- inside / outside
- holding / being held by
- chasing / being chased by
- attached to / separated from

Two images can contain identical objects and still express opposite scenes.

### 3.4 Counts and quantifiers

“Two people holding three umbrellas” is not equivalent to “three people holding two umbrellas.” Likewise:

- exactly three apples
- at least four chairs
- no bicycles
- one red cup and two blue cups

Counting interacts with object recognition and scene complexity. A single count error may invalidate an otherwise convincing match.

### 3.5 Actions and roles

“A child feeding a horse” is not the same as “a horse being fed by an adult while a child watches.” The scene may include the same entities but differ in who performs the action and who receives it.

### 3.6 Negation, exclusion, and exceptions

“A street with pedestrians **but no vehicles**” makes the **absence** of vehicles important. Systems that mainly reward recognized positive concepts may treat a street with cars as highly similar because “street” and “pedestrians” are present.

Negation is especially subtle because absence can be difficult to establish from a single viewpoint: not seeing an object is not always evidence that it is not present.

### 3.7 Order, time, and causality

A two-panel diagram showing **water heating before it evaporates** has a different meaning from a diagram with the sequence reversed. Similarly, an image depicting the *effect* of an event is not necessarily evidence for the *cause* of that event. These are more demanding than identifying a set of visible objects.

### 3.8 Purpose and context

An image can correctly depict a solar panel while being the wrong illustration for a passage about **how partial shading reduces power output**. The query is not merely asking *what is in the image*. It is asking *whether the image serves a particular explanatory purpose*.

---

## 4. The central failure: recognizing the ingredients but missing the structure

Imagine three captions:

1. “A white dog chases a black cat.”
2. “A black dog chases a white cat.”
3. “A black cat chases a white dog.”

They use nearly the same words. But they describe three different scenes.

A retrieval system can respond strongly to the recurring words—*dog, cat, white, black, chases*—while paying insufficient attention to **which adjective belongs to which animal** and **which animal is doing the chasing**.

This behavior is sometimes called *bag-of-concepts* or *bag-of-words-like* matching. It is an **informal description of a failure mode**, not a statement that modern image embeddings literally ignore word order or that all models behave identically.

The point is that an overall image–text similarity score can be high even if a crucial relation is wrong.

### Why the error is easy to miss

A human skimming a results page might see the expected dog and cat and initially think the search worked. A benchmark with weak or incomplete labels might likewise count an approximately matching image as acceptable. But the user asked for an **exactly specified scene**, not merely a scene about those animals.

---

## 5. Attribute binding: the right property on the wrong object

**Attribute binding** asks which attribute belongs to which entity.

Query:

> **A girl in a green coat holds a red umbrella beside a man in a blue jacket.**

Possible errors:

- The **man** wears the green coat.
- The umbrella is **blue**, while the man's jacket is **red**.
- The girl and man are present, but the **man** holds the umbrella.
- A red umbrella appears in the background and is **not held by anyone**.

A coarse retriever can see *girl, man, green, blue, red, umbrella* and still get the scene wrong. What matters is the binding between the people, their clothing, and the umbrella.

This gets harder when an image contains multiple similar objects, crowded scenes, partially occluded people, or lighting that changes the perceived colors.

---

## 6. Spatial reasoning: the right objects in the wrong places

Relations such as **left**, **behind**, **inside**, and **above** sound simple, but they can be ambiguous in images.

Query:

> **A glass is behind a red bowl, and a fork is to the right of the bowl.**

The system must distinguish at least two independent relations. An image where the glass is in front of the bowl and the fork is on the left fails the request even though all three objects are present.

### Visual ambiguity makes this more difficult

- **Camera viewpoint:** “left of” can be interpreted from the viewer's perspective or a subject's perspective.
- **Occlusion:** an object partly hidden behind another may be harder to identify.
- **Depth:** objects that appear close in 2D may be separated in 3D.
- **Scale:** perspective can make a small nearby object appear larger than a distant one.
- **Unclear boundaries:** some objects overlap, making “inside” or “beside” difficult to determine.

Some apparent retrieval errors therefore arise from perception or ambiguous wording, not solely an inability to reason. This distinction matters when judging whether a model truly failed.

---

## 7. Conjunctions: every required condition must be true

Compositional queries often have the form:

> Find an image with **A and B and C and D**.

For example:

> **A yellow taxi parked behind a white bus on a rainy street at night.**

Candidates might satisfy:

| Candidate | Yellow taxi | White bus | Taxi behind bus | Rainy | Night | Entire query satisfied? |
|---|---|---|---|---|---|---|
| A | Yes | Yes | Yes | Yes | Yes | **Yes** |
| B | Yes | Yes | **No** | Yes | Yes | **No** |
| C | Yes | Yes | Yes | **No** | Yes | **No** |
| D | Yes | **No** | Yes | Yes | Yes | **No** |

B, C, and D could still be *semantically close* to the request. But a near match is not necessarily a valid match.

### Why adding conditions changes the problem

Every extra condition narrows the set of acceptable images. If a query has one broadly defined concept, many images qualify. If it has six interacting conditions, very few may qualify. The retrieval task becomes less about finding an image from a general category and more about **distinguishing valid scenes from extremely similar invalid scenes**.

Not all attributes carry equal practical importance, however. In some applications one wrong detail is fatal; in others an approximate match is useful. So the definition of “correct” also depends on the user's intent.

---

## 8. Negation and absence: a missing thing may be the main requirement

Compare:

- “A kitchen with a person.”
- “A kitchen **without** any person.”

These share most of their words. The word **without** reverses a central requirement.

Other examples:

- “A cyclist **not wearing a helmet**.”
- “A road sign **without text**.”
- “A beach with **no boats visible**.”
- “Three cups, **none of which are blue**.”

A wrong result may match every positive element while violating only the exclusion. The problem is that an absent object does not provide an obvious visual feature in the way a present object does.

Also note the difference between **“there is no boat in the scene”** and **“no boat is visible in this image.”** The second can be checked from the picture; the first may be impossible to establish from a single photograph. Sometimes the query itself requests knowledge that the image cannot prove.

---

## 9. Hard negatives: the most convincing wrong answers

A **hard negative** is an incorrect candidate that closely resembles a correct one.

For the query “a red bird sitting **above** a blue bird,” a hard negative could depict the **blue** bird above the **red** bird. Both images contain the correct objects and colors; only the relationship is swapped.

Other hard negatives differ by one detail:

- correct objects, swapped colors;
- correct clothing, worn by the wrong person;
- correct count except for one extra item;
- correct action but reversed actor and recipient;
- correct objects with the wrong spatial arrangement;
- correct topic but missing the required event or mechanism.

### Why hard negatives matter disproportionately

In an enormous image collection, a system may find thousands of superficially relevant results. The challenge is not identifying obvious unrelated pictures—it is ranking a truly correct image above many *plausible near misses*.

A result list can therefore look excellent at first glance and still be systematically wrong about the relationships the user cares about most.

---

## 10. Compositional generalization: understanding a combination never seen before

A system might have seen countless images and captions involving:

- red bicycles;
- blue helmets;
- children riding bikes;
- dogs following people.

But it may rarely have encountered the precise combination:

> **A child in a blue helmet pushing a red bicycle while a dog walks in front.**

The question is whether familiarity with individual concepts transfers to **novel configurations** of those concepts.

A model can do well on common combinations by drawing on learned associations. The deeper challenge is recognizing an unusual combination **without treating it as implausible simply because it is uncommon**.

This is one reason that performance on familiar scenes does not necessarily predict performance on unusual or deliberately counter-stereotypical scenes.

---

## 11. Paraphrase instability: the same meaning, different retrieval results

These queries are semantically equivalent in ordinary usage:

- “A brown dog to the left of a white cat.”
- “A white cat with a brown dog on its left.”
- “The brown dog stands left of the white cat.”

If the result ranking changes sharply across such paraphrases, the system may be responding to superficial wording rather than consistently tracking the underlying relationship.

The 2026 **PinPoint** benchmark explicitly probes this weakness. Its authors report **25.1% performance variation across instruction paraphrases for the best models they tested**. That number is specific to the study's evaluation, not an intrinsic property of all modern retrievers. [1]

### Why this is a problem for users

Most users do not know the wording a model “prefers.” If an ordinary paraphrase changes whether the right image is returned, search quality becomes unpredictable and dependent on phrasing rather than meaning.

---

## 12. Multiple reference images make composition harder

Some retrieval tasks use a picture *and* an instruction:

> Reference picture: a green sofa in a living room.
>
> Instruction: “Find a similar arrangement, but with a blue sofa and the same style of lamps.”

This is usually called **composed image retrieval (CIR)**.

A still harder request might combine **two reference images**:

> Keep the chair design from Image 1, the room layout from Image 2, and replace the carpet with a geometric pattern.

The search needs to respect multiple visual sources and distinguish which features should stay, change, or be ignored.

PinPoint reports that **multi-image queries performed about 40–70% worse across tested methods**, depending on the method and comparison. The study contains 7,635 queries and 329,000 relevance judgments; 13.4% of queries use multiple reference images. [1]

### Important terminology distinction

**Compositional reasoning** is the broader ability to respect the parts and relationships expressed in a request. **Composed image retrieval** is a particular retrieval setting, usually involving a reference image and a text instruction, sometimes multiple reference images. They overlap, but they are not identical.

---

## 13. From matching to reasoning: why the difficulty increases sharply

Image retrieval can demand different levels of understanding:

**Level 1 — Topic:** “Find dogs in parks.”

**Level 2 — Attributes:** “Find a black dog wearing a yellow collar in a park.”

**Level 3 — Relationships:** “Find a black dog sitting behind a child who is holding a yellow leash.”

**Level 4 — Combined constraints:** “Find a black dog sitting behind a child, where the child holds the yellow leash and a second dog is visible farther away, but no adults appear.”

**Level 5 — Explanatory or inferential need:** “Find an illustration that makes it clear why the rear dog is farther away and shows how relative size in the picture reflects perspective.”

The levels are explanatory examples, **not a universally agreed benchmark hierarchy**.

Going from the first to the fifth level changes the task qualitatively. The search must account for relationships, exceptions, and what the visual material conveys to a reader—not just which concepts it depicts.

---

## 14. Why a single overall similarity score can be misleading

Suppose a query asks for:

> “A woman in a red dress holding a black umbrella while standing **behind** a blue car.”

An incorrect candidate might match:

- the woman;
- the red dress;
- the black umbrella;
- the blue car;
- the outdoor setting;
- the lighting;
- the general appearance.

But the woman is **in front of** the car.

A high similarity score tells us the image is broadly related to the description. It does **not necessarily certify** that every requested relation is true.

This is not a claim that all similarity-based models ignore relationships. They can encode and recover many of them. The problem is that broad alignment scores can remain high for *near matches with decisive errors*, especially under difficult candidate sets.

The retrieval failure often becomes visible at the **ranking stage**: a visually impressive near miss outranks a less superficially similar image that actually satisfies the query.

---

## 15. Some errors are failures of vision, others of reasoning

It helps conceptually to distinguish several sources of failure—even though they interact in real systems.

| Failure type | What has gone wrong? | Illustrative example |
|---|---|---|
| Visual recognition | An object or property is not correctly detected | A dark blue jacket is mistaken for black |
| Attribute binding | Correct property attached to wrong entity | Red hat on the man instead of the woman |
| Relation interpretation | Objects detected, relation reversed | Cat above dog instead of below |
| Quantification | Wrong number of objects | Four apples instead of three |
| Negation | An excluded item is present | Cars appear in a “no cars” scene |
| Query interpretation | Wording is misunderstood | “Behind” interpreted from the wrong viewpoint |
| Ranking | A near miss outranks the truly valid result | Correct objects, wrong person holding the item |
| Contextual relevance | Image matches topic but not the purpose | Solar-panel photo instead of evidence about shading |
| Annotation/evaluation | A valid result is not recognized as valid | Multiple correct pictures, only one marked relevant |

The observable symptom—**the wrong image appeared first**—does not uniquely identify which of these causes is responsible. That uncertainty is part of why the broader problem remains difficult to measure.

---

## 16. When the query itself is ambiguous or impossible to verify

Not every disagreement about relevance indicates a broken model.

Consider:

> “A person standing near the old bridge.”

What does **near** mean? Two meters? Twenty meters? Does “old” refer to age, architectural style, or physical condition?

Or consider:

> “An image of the exact moment when the driver notices danger.”

A single static picture may not establish someone’s internal mental state, and there may be no uniquely correct interpretation.

Other ambiguous requests include:

- “A larger cup beside a smaller bowl” when perspective confounds size.
- “A child behind the tree” when the child is mostly hidden.
- “A person preparing to jump” when intention is not observable.
- “An image proving that a machine is safe” when safety is not visually inferable.

This produces a second kind of retrieval difficulty: **whether the requested information can be read from the image at all**. Sometimes the system may be blamed for failing to answer an underspecified or unverifiable visual question.

---

## 17. Why real image collections make the problem harder

In a toy example, there might be only four candidates, and the right answer is obvious. A real retrieval collection can contain millions of images:

- many near-duplicates;
- slightly different viewpoints;
- cropped or blurry versions;
- stock and editorial imagery;
- diagrams and natural photos;
- images with misleading captions;
- images with no useful captions;
- images where the relevant detail occupies only a tiny region.

A query can have **many partly correct results but very few fully correct ones**. The system must sort through a collection full of subtle confounders, not simply choose between one perfect match and one unrelated picture.

### Metadata can mislead as well as help

A caption might accurately say “two athletes competing,” yet omit who is leading whom. Another might say “diagram of bridge stresses” without indicating whether the diagram displays tension, compression, or both. Some descriptions mention content not clearly visible in the image.

Thus, the retrieval problem can contain conflicting evidence: **what the image appears to show** and **what its attached text says** do not always line up.

---

## 18. Why this matters beyond toy queries

### E-commerce

A shopper asks for **brown ankle boots with black laces, not black boots with brown laces**. Attribute swaps can produce products that look broadly right but fail the shopper's exact specification.

### Educational illustrations

A teacher needs a diagram of **which forces act on a suspended load and in which directions**. A broadly related engineering diagram may be actively misleading if its arrows show a different mechanism.

### Accessibility

A person relying on an image description needs to know **who is handing an object to whom**. Confusing actor and recipient can invert the story being communicated.

### Scientific search

A researcher may need an image of **a specific structure adjacent to, not overlapping, another structure**. Fine spatial distinctions are central to the scientific question.

### Journalism and archives

An editor might need a photograph documenting **a specific action**, not merely the same people in the same location. Broad topical similarity is not adequate evidence that the requested event is depicted.

### Safety-critical settings

When a search result is used to support a medical, industrial, or forensic claim, an apparently minor mismatch may change its meaning. Retrieval output in such settings is not itself evidence of correctness and requires appropriate independent verification.

These applications illustrate why compositional accuracy matters; they are **not claims that any particular deployed retrieval product fails in each example**.

---

## 19. How the issue connects to TREC AToMiC

TREC AToMiC asks a related—but not identical—question:

> Given an article section, which image would be appropriate to attach to it?

The 2023 track exposes fields such as page title, section title, hierarchy, and contextual descriptions. Candidate images include pixels and associated caption-like text. [3]

Suppose an article section is titled:

> **How partial shading changes the electrical behavior of photovoltaic panels**

Several images could be topical:

1. A photograph of a rooftop with solar panels.
2. A diagram of a solar cell's structure.
3. A graph showing electrical output under partial shading.
4. A diagram explaining current flow when different cells are shaded.

The first two may be related to the article's general subject but fail to illustrate the **specific mechanism**. The third and fourth may better address the section's purpose, depending on the text and intended audience.

### What makes this a compositional/contextual problem

The retrieval need may combine:

- a **topic**: solar panels;
- a **condition**: partial shading;
- a **relationship**: shading affects electrical behavior;
- a **purpose**: explain a mechanism to the reader.

Recognizing “solar panel” is a small part of fulfilling this full request.

### Important boundary

AToMiC is principally an **image-suggestion / contextual relevance benchmark**. It is not, by itself, a pure test of spatial relationship understanding or attribute binding. Its relevance to compositional reasoning comes from the more demanding question of **whether an image satisfies the needs of the surrounding context**, not merely whether its content is similar to the text. [3, 4]

---

## 20. What the strongest 2026 evidence actually says

### PinPoint (CVPR 2026)

The paper *PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing* reports:

- **7,635** queries;
- **329,000** relevance judgments;
- **23** query categories;
- approximately **9.1** correct results per query on average;
- explicit hard negatives;
- **six** paraphrases per query;
- multi-image queries accounting for **13.4%** of queries.

Across 20-plus evaluated methods, the best reported **mAP@10 was 28.5%**. The authors also report that the best systems still returned hard negatives in **9% of cases**, that paraphrase changes caused **25.1% performance variation**, and that multi-image queries performed **40–70% worse** across methods. [1]

**What that supports:** On this benchmark, current methods have substantial difficulty selecting correct images under complex instructions, explicit near misses, and multiple visual inputs.

**What it does not support:** A claim that every 2026 image retrieval model is capped at 28.5%, or that the number measures universal compositional reasoning capability.

### MR²-Bench (EMNLP 2026)

The paper *MR²-Bench: Going Beyond Matching to Reasoning in Multimodal Retrieval* focuses on logical, spatial, and causal inference over images, diagrams, puzzles, and complex multimodal inputs. It contains **1,309 curated queries**.

The authors report that **Seed1.6-Embedding** scored **77.78 Recall@1 on MMEB** but only **9.91 Recall@1 on MR²-Bench**. [2]

**What that supports:** Strong conventional multimodal retrieval performance need not transfer to difficult reasoning-oriented retrieval scenarios.

**What it does not support:** A controlled estimate that the model “lost exactly 67.87 percentage points of compositional ability.” The scores come from **different benchmarks with different task distributions**.

### SugarCrepe (NeurIPS 2023; still conceptually relevant)

SugarCrepe tests whether vision-language systems can distinguish an image's correct caption from plausible incorrect captions whose objects, attributes, or relations have been changed. It also highlights an important measurement problem: some older compositionality benchmarks could be exploited by models that relied on language-side shortcuts rather than visual understanding. [5]

**What that supports:** It is possible to score well on a benchmark without demonstrating the visual composition skills that the benchmark was meant to measure.

---

## 21. Evaluation is part of the unsolved problem

### 21.1 One “ground truth” does not mean one valid image

An image search request may have ten, a hundred, or thousands of legitimate answers. A dataset that names one target image may mark equally good images as wrong.

For example, the request **“a red mug on a wooden table”** might be satisfied by many photographs, even though a benchmark originally paired the caption with only one image.

This matters because measured retrieval quality is influenced by which answers have been annotated—not only by what the retrieval system actually knows.

### 21.2 A wrong image can be almost indistinguishable from a right one

A candidate may differ by one critical relation while matching everything else. Evaluation needs to distinguish **partially relevant**, **fully correct**, and **unverifiable** results. When labels are coarse, those differences may disappear.

### 21.3 Benchmarks can contain shortcuts

If wrong answers have unusual wording, grammatical artifacts, or systematic text cues, a model might choose correctly without understanding the picture. A good score would then exaggerate the ability being measured. SugarCrepe was motivated in part by this issue. [5]

### 21.4 Human annotators can reasonably disagree

For an ambiguous photograph, two careful people may differ on whether an object is “behind” another. They may also disagree on whether an educational illustration is sufficiently informative. Relevance can be context dependent rather than binary.

### 21.5 Different metrics answer different questions

A retrieval system might put many related images somewhere in the top thousand while still placing a wrong near match at rank one. Broad candidate coverage and first-result correctness are not identical properties.

Therefore, a headline score can hide the particular failure a user experiences when they click the first result.

---

## 22. The deepest conceptual issue: visual relevance is not one thing

The word **relevant** can refer to several different properties:

1. **Topic relevance:** The image is about the requested general subject.
2. **Object relevance:** The required entities appear in the image.
3. **Attribute relevance:** They have the required colors, shapes, properties, or counts.
4. **Relational relevance:** The entities interact or occupy positions as specified.
5. **Logical relevance:** The full request, including exclusions and conditions, is satisfied.
6. **Contextual relevance:** The image serves the user's intended purpose.
7. **Evidential relevance:** The image actually supports the claim a user wants it to illustrate.

A result can satisfy the first two and fail the rest.

That is the reason **“the image seems similar”** is not enough. Similarity and correctness can diverge in predictable ways, particularly when the query's important information is expressed through relations rather than object names.

---

## 23. Three statements that are easy to confuse

**Statement A: “Modern retrievers cannot understand relationships.”**

Too strong. Many current models demonstrate useful sensitivity to relationships and can succeed on numerous compositional queries.

**Statement B: “Modern retrievers always understand relationships when their similarity scores are high.”**

Also false. A high ranking may reflect topical or visual overlap even when a required relationship is violated.

**Statement C: “Compositional retrieval remains unreliable under challenging, carefully controlled conditions.”**

This is the more defensible 2026 research claim, supported by the reported difficulties in PinPoint and MR²-Bench. [1, 2]

The unresolved issue is therefore one of **reliability, precision, generalization, and evaluation**, not the absolute absence of any compositional capability.

---

## 24. Final explanation in everyday language

Imagine searching through a huge library of pictures. You ask for:

> **A little boy in a yellow raincoat holding a red umbrella, standing to the right of a woman in a blue coat, with a black dog between them.**

The search system brings you a picture with:

- a boy;
- a yellow raincoat;
- a red umbrella;
- a woman;
- a blue coat;
- a black dog.

It appears very close to what you asked for. But look carefully:

- the boy is **on the left**;
- the **woman** is holding the umbrella;
- the dog is **behind the woman**, not between them.

The picture has almost every ingredient and still tells the **wrong story**.

That is the core of the compositional reasoning problem in image retrieval.

**The challenge is not merely recognizing what exists in an image. It is reliably respecting what belongs to what, what is happening to whom, where things are, what is absent, and why those distinctions matter to the person's actual request.**

---

## Sources and further reading (research context only)

The links below are sources supporting the problem description; they are **not** a list of recommended solutions.

1. Mahadev et al. (CVPR 2026), **PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing**.  
   https://openaccess.thecvf.com/content/CVPR2026/html/Mahadev_PinPoint_Evaluation_of_Composed_Image_Retrieval_with_Explicit_Negatives_Multi-Image_CVPR_2026_paper.html
2. Zhou et al. (EMNLP 2026), **MR²-Bench: Going Beyond Matching to Reasoning in Multimodal Retrieval**.  
   https://aclanthology.org/2026.emnlp-main.538/
3. TREC AToMiC, **2023 Track Guidelines** (image-suggestion task and collection fields).  
   https://trec-atomic.github.io/trec-2023-guidelines/
4. TREC AToMiC, **2024 Track Guidelines** (long-form, context-rich image suggestion).  
   https://trec-atomic.github.io/trec-2024-guidelines/
5. Hsieh et al. (NeurIPS 2023), **SugarCrepe: Fixing Hackable Benchmarks for Vision-Language Compositionality**.  
   https://proceedings.neurips.cc/paper_files/paper/2023/file/63461de0b4cb760fc498e85b18a7fe81-Paper-Datasets_and_Benchmarks.pdf
6. Liu et al. (CVPR Workshops 2026), **A Sanity Check on Composed Image Retrieval** (ambiguity and benchmark evaluation).  
   https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/html/Liu_A_Sanity_Check_on_Composed_Image_Retrieval_CVPRW_2026_paper.html

---

*This file deliberately excludes proposed techniques, algorithms, training recipes, system designs, code, and future-work plans.*
