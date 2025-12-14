---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	plan(plan)
	question_to_queries(question_to_queries)
	retrieve(retrieve)
	answer(answer)
	polish(polish)
	knowledge_base(knowledge_base)
	outline(outline)
	generate_report(generate_report)
	__end__([<p>__end__</p>]):::last
	__start__ --> plan;
	answer --> polish;
	knowledge_base --> plan;
	outline --> generate_report;
	plan -. &nbsp;stop&nbsp; .-> outline;
	plan -. &nbsp;qa&nbsp; .-> question_to_queries;
	polish --> knowledge_base;
	question_to_queries --> retrieve;
	retrieve --> answer;
	generate_report --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
