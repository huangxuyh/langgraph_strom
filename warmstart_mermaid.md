```mermaid
flowchart TD
    WS_START([Warmstart begin]) --> GEN_EXPERTS["generate_experts (planner LLM)"]
    GEN_EXPERTS --> LOOP_EXP{for each expert}
    LOOP_EXP --> GEN_Q[planner LLM: EXPERT_QUESTION_PROMPT]
    GEN_Q --> Q2Q_WS[question_to_queries_node]
    Q2Q_WS --> RETRIEVE_WS[retriever.retrieve]
    RETRIEVE_WS --> ANSWER_WS["answer_node (Expert)"]
    ANSWER_WS --> NEXT_TURN{next warmstart turn?}
    NEXT_TURN -->|more turns for expert| GEN_Q
    NEXT_TURN -->|next expert| LOOP_EXP
    NEXT_TURN -->|done| WS_RESET[reset pending/control and return to main graph]
    
```