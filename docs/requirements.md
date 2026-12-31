# LM05 requirements and V7 scope

The course brief defines what the group must demonstrate. The team's
[V7 plan (Vietnamese PDF)](LM05-Phan-cong-V7.pdf)
defines the dataset, model, comparisons and division of work for ChartLens.
Use the [interfaces](interfaces.md) for integration and the
[experiment protocol](experiment.md) for sampling, scoring and analysis.

In the PDF, pages 1–2 cover scope and scheduling, pages 3–6 give each
member's tasks, pages 7–8 cover evaluation and label review, and page 9
defines error reporting and paper responsibilities.

## Course deliverables

| Deliverable | What to include |
| --- | --- |
| Seminar | At most 20 slides including title and references. Explain the motivation, scope, input/output example, visual illustration, related methods, data, baseline, proposed approach, evaluation, analysis plan and future directions. Final results are optional at this stage. |
| Final paper | English PDF using the [ACL Short Paper template](https://github.com/acl-org/acl-style-files) unchanged. Limit the main text to four pages. References are excluded. Use an optional appendix for supporting details such as prompts. |
| Reproduction package | Link the compressed code, shareable data and notebook on Google Drive from the paper. Include a README with the environment and commands. Check the link permissions. |

The paper should explain the task independently of the method. Include a
concrete example, a visual, data sources and quality checks, related work,
method, experimental setup, quantitative results and analysis of individual
successes and failures. Explain observed causes, limitations and next steps.
Summarize any proposed changes to the reference method and cite reused code,
models, data, libraries, figures and results.

The course allows adapted methods and existing implementations. Vietnamese
data is encouraged for extra credit. Exact reproduction of the reference
paper is optional.

## Team research question

Does letting a vision-language model choose chart-reading tools improve
numeric answers on Vietnamese bar charts? Each example pairs one rendered
chart with one Vietnamese question. The expected output is a number in the
unit requested by the question.

For example, suppose a chart shows revenue of 6.2 billion VND for 2020.
For “Theo biểu đồ, doanh thu năm 2020 là bao nhiêu tỷ đồng?”, the expected
output is `6.2`. This is an illustrative example.

V7 uses Vietnamese redraws of [ChartBench](https://huggingface.co/datasets/SincereX/ChartBench/tree/main)
and takes [ChartAgent, Appendix C](https://aclanthology.org/2026.acl-long.843.pdf)
as a starting point. The English originals support translation checks. All
four configurations use the same Vietnamese inputs and frozen
`Qwen/Qwen2.5-VL-3B-Instruct` weights with greedy decoding.

| Config | V7 behavior | Question answered by comparison with B |
| --- | --- | --- |
| A | Answer directly from the image and question, without tools. | B − A measures the change from direct answering to the full agent. |
| B | Answer immediately or choose crop, zoom or any of the five vision tools. | Reference for the three comparisons. |
| C | Use the same agent loop with only crop and zoom enabled. | B − C measures the contribution of specialized tools. |
| D | Extract keywords once, then locate the bar and read or measure its value in a fixed order. | B − D compares flexible and fixed execution. Model calls and retries can also differ. |

## Team handoffs

| Owner | Supplies | Paper contribution |
| --- | --- | --- |
| TV1 | Vietnamese data, table-based splits, label audit, evaluator and reproducible results notebook | Data, metrics, uncertainty and results by chart type |
| TV2 | Shared model client/server, A and D, environment and cost measurements | Abstract, introduction, task example, model, A/D, final paper and packaging |
| TV3 | Shared OCR, color, bar, label and measurement functions for B and D | Vision methods and annotated examples of correct and incorrect readings |
| TV4 | B/C agent loop, image transforms, prompts, traces and error counts | Related work, changes from ChartAgent, agent design and failure cases |

The team reviews conclusions and checks the paper's numbers against the notebook.
The [pipeline registry](../src/chartlens/pipelines/__init__.py) lists what the
current checkout can run. A, B, C and D are registered. B and D need the
TV3 toolkit. C can execute only crop and zoom. Validation on the shared
server is still needed before freezing the agents.
