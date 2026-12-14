# ICML 2027: call for papers, contribution types and policies

Accessed 2026-12-12 (the proposal date). Primary sources were fetched directly from icml.cc and saved as text under `/ICONAS/users/rishabh/reframe/external/venue/` (`cfp.txt`, `ct.txt`, `genai.txt`, `ai.txt`, `dates.txt`, `rr.txt`, `blog.txt`). A search-engine summary agreed with these pages. Quotes are from the pages; paraphrase is marked.

**The pages are still changing.** The CFP says: "ICML is planning to make some updates to the submission process (but not the submission format). We will announce them by December 15, please stay tuned." Re-read every page below after 2026-12-15 and again before the abstract deadline.

## Sources

| Page | URL |
|---|---|
| Call for Papers | https://icml.cc/Conferences/2027/CallForPapers |
| Dates | https://icml.cc/Conferences/2027/Dates |
| Contribution Types | https://icml.cc/Conferences/2027/ContributionTypes |
| Author Instructions | https://icml.cc/Conferences/2027/AuthorInstructions |
| Generative AI policy for authors | https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors |
| Reciprocal reviewing and submission quotas | https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas |
| LLM policy for reviewers | https://icml.cc/Conferences/2027/LLM-Policy |
| Style files and example paper | https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip , https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf |
| ICML blog, "New Peer Review Policies for ICML 2027" (24 Nov 2026) | https://blog.icml.cc/ |

## Dates (all "Anywhere on Earth")

| Event | Date |
|---|---|
| Suggested OpenReview account creation deadline | Dec 31, 2026 |
| Submission site opens | Jan 8, 2027 |
| **Abstract deadline** | **Jan 14, 2027, 11:59 PM AOE** |
| **Full paper deadline** | **Jan 22, 2027, 11:59 PM AOE** |
| First-stage rejection notification | Feb 23, 2027 |
| Reviewing period (reciprocal reviewers) | Feb 24 to Mar 16, 2027 |
| Final decisions | May 3, 2027 |
| Conference | Jul 31 to Aug 6, 2027, Rio de Janeiro, in person (expo Jul 31, tutorials Aug 1, main Aug 2-4, workshops Aug 5-6) |

Both deadlines say "AOE or ..." in the raw HTML. In the raw HTML the line ends with "or" and is followed by a `<span class="abstractdeadline-countdown">` element filled by a jQuery countdown script (the span is empty in the static HTML), so I read it as a client-side countdown, not a second deadline. This is an inference from the markup. The Dates page lists Jan 14 and Jan 22 AOE only. "Abstract and paper submission deadlines are strict. In no circumstances will extensions be given."

**The PDF's dates (abstract Jan 14, 2027; full paper Jan 22, 2027) match the official pages. No contradiction on dates.** AOE is UTC-12, so 11:59 PM AOE on Jan 14 is 11:59 UTC on Jan 15, and Jan 22 AOE is 11:59 UTC on Jan 23. Use the site's own time-zone display as the authority.

## Format

- "8 pages for the main paper, with unlimited pages for references, the impact statement, and appendices", single file. "Any submission whose main body goes over the 8 page limit will be automatically rejected." Accepted papers get one extra page. LaTeX only, ICML 2027 style files; "Submitted papers that do not conform ... will be rejected without review."
- No separate deadline for supplementary material; code and data may be supplied as an anonymised supplementary zip or PDF (author names and licences removed).
- An impact statement is required (before References, outside the page limit; not mandatory for position papers). Accepted papers must provide a lay summary with the camera-ready.
- Camera-ready tip from the Author Instructions: "Replace arXiv citations with peer-reviewed papers where possible"; PC chairs run an automated reference checker, so every `paper/references.bib` entry must be correct. Many 2026 sources here exist only as arXiv preprints, which is acceptable but should be revisited at camera-ready.

## Anonymisation and preprints

- Double-blind. "refer to their prior work in the third person wherever possible. They should refrain from including acknowledgements, grant numbers, or links to public code repositories in their submissions." Anonymous references to own work under review must be uploaded as supplementary material.
- CFP text (quoted): "Authors are allowed to post versions of their work on preprint servers such as arXiv. They are also allowed to give talks on the work(s) submitted to ICML during the review. However, under no circumstances should the work be advertised as an ICML submission at any time during the review period ... If the authors have posted or plan to post a non-anonymized version of the paper online before the ICML decisions are made, the submitted version must not refer to the non-anonymized version." Also: "Advertising work (e.g., in a talk, on social media) as being under submission to ICML during the review period is forbidden."
- **Consequence for this project:** the repository must not be linked from the paper; any code supplement must be anonymised (no names, no licences). The `external/` code I cloned (MIT / unlicensed third-party code) must be cited, not copied into the submission.

## Contribution types (Contribution Types page)

Exactly one must be chosen at submission: General (most papers), Theory, Application-driven, Concept and Feasibility, Negative Results, Datasets / Evaluations / Benchmarks, Position. "The selected Contribution Type should describe the paper's primary scientific contribution." It guides reviewing and reviewer / AC matching.

Relevant to REFRAME:
- **General**: "new methods, algorithms, empirical findings, conceptual insights, systems, applications, or combinations", evaluated by "the standard expectations for machine learning research". This is the fit for a positive nonlinear-interface result. The novelty analysis in `REVIEW.md` says the method novelty is thin, so the empirical case must carry it.
- **Theory**: "primary contribution consists of theoretical analysis, mathematical results, new theoretical frameworks, or proofs". Props. 1-2 and the twist example are a standard identity and a toy calculation; they would not carry a Theory submission.
- **Concept and Feasibility**: "a highly novel idea with potentially broad significance whose full scope cannot reasonably be validated within a single paper ... not intended for preliminary or incomplete work. The originality and significance bar ... is high." Not appropriate.
- **Negative Results**: "a rigorous and informative negative finding that changes our understanding of an important question ... A failed experiment alone is not sufficient ... The originality and significance bar ... is high." Matches PDF p.15 ("a failed method with weak evidence is not enough").

## Generative-AI disclosure (new in 2027, absent from the PDF's plan except a general line on p.15)

- **Every submission must include an "AI Disclosure Statement"** at the end of the paper, before or after the references; it does not count toward the page limit.
- Substantive uses requiring disclosure include: generating or substantially developing research ideas; developing theoretical models; formulating mathematical claims or assisting with proofs; designing or modifying experiments; "implementing methods or generating substantial portions of experimental code"; data analysis; interpreting results; "conducting or synthesizing literature reviews when the output materially informs the paper"; generating or modifying figures and tables; drafting substantial portions of the manuscript. "Authors should err on the side of disclosure."
- Not required: spelling, grammar, formatting, minor clarity edits.
- If generative AI is part of the research methodology, its use must be described in the main paper in enough detail to reproduce.
- **For this project:** the literature review, search triage and baseline-spec compilation in `docs/literature/` were produced by an AI agent (Claude). That falls under "conducting or synthesizing literature reviews", and any agent-written code falls under code generation. Keep the interaction log and tag AI-written artifacts in commit messages so the statement can be written accurately.

## Reciprocal reviewing and quotas (not in the PDF)

- No author on more than 20 submissions. Each submission must designate one author as its reciprocal reviewer at abstract registration; that author must be eligible, register as a reviewer, and complete assigned reviews (Feb 24 to Mar 16, 2027). An author can be the designated reviewer for at most 6 submissions.
- **Eligible** = at least one paper accepted by Jan 14, 2027 at a listed venue (ICML, NeurIPS, ICLR, UAI, AISTATS, JMLR, TMLR, ACL family, CVPR/ICCV/ECCV, AAAI, IJCAI, ICRA, IROS, RSS, CoRL, KDD, COLT, among others). Workshop papers do not count. Eligibility is read from OpenReview profiles, and an incomplete profile "may lead to desk rejection".
- Each author may appear on at most one submission with no eligible reciprocal reviewer; an author who is not eligible may appear on at most 2 submissions; authors with 3 or more submissions must serve on the program committee.
- Submissions that do not meet these requirements "will be desk rejected". **Action:** every author needs a complete OpenReview profile, ideally created by Dec 31, 2026 (institutional email activates immediately; otherwise up to two weeks), and the author list must be final at the abstract deadline.

## Other items that differ from or are absent in the PDF plan

1. **Author list is frozen at the abstract deadline** (Jan 14): "After the abstract deadline, authors may be reordered, but not added or removed." Title and abstract may still be edited, but "placeholder" abstracts that are substantially rewritten risk removal. The PDF schedule (section 13, on PDF p.14, which has Jan 14 to 22 as "Submit abstract; complete paper") is compatible, but note that a complete author list and a real abstract are due on Jan 14.
2. **Two-stage review.** Papers can be rejected at a first stage (area chair, confirmed by a senior AC) with notification by Feb 23, before full review. An incomplete experimental story (single seed, missing controls) risks this stage.
3. **Mandatory AI Disclosure Statement** (above).
4. **Reciprocal-reviewer and quota rules** (above); desk-rejection risk if the designated reviewer fails to review.
5. **No public code links and no acknowledgements** in the submission.
6. **OpenReview is the submission system**, opening Jan 8; account creation is suggested by Dec 31.
7. The CFP promises additional submission-process updates on Dec 15, so this file is provisional.

I found no difference between the proposal's stated deadlines and the official ones.

On 2026-12-13 the style bundle linked from the [official call](https://icml.cc/Conferences/2027/CallForPapers)
downloaded successfully. Its SHA-256 is `d0160e57f2814c65bbe5cf6ac2acfb001e4a3abc0b3061f16e00c5ce76823905`.
The manuscript builds in blind mode using the unmodified bundle via `make -C paper`. The [AI disclosure policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)
places the statement before or after the references, outside the eight-page main-body limit.
