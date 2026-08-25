# The CrewAI crew

Four agents, sequential, each built entirely from its prompt file. Only the Retrieval
Agent can read the corpus, and the execution policy enforces that.

```mermaid
graph LR
    Q["<b>Query Analysis Agent</b><br/>prompts/query_agent.yaml<br/><i>rewrite → retrieval query</i>"]
    R["<b>Retrieval Agent</b><br/>prompts/retrieval_agent.yaml<br/><i>gather evidence</i>"]
    V["<b>Validation Agent</b><br/>prompts/validation_agent.yaml<br/><i>sufficient?</i>"]
    A["<b>Answer Agent</b><br/>prompts/answer_agent.yaml<br/><i>grounded + cited</i>"]

    TOOL["🔧 document_vector_search<br/><i>the only tool</i>"]
    POLICY{{"ExecutionPolicy<br/>allow-list"}}
    STORE[("LlamaIndex<br/>PGVector")]

    Q -->|query| R
    R -->|evidence| V
    V -->|verdict| A
    Q -.->|context| V
    Q -.->|context| A
    R -.->|context| A

    R --> POLICY
    POLICY -->|permitted| TOOL
    TOOL --> STORE

    OTHER["Query · Validation · Answer agents"] -.->|blocked| POLICY

    style Q fill:#eaf1f8,stroke:#4a6fa5
    style R fill:#eaf5ee,stroke:#4a8560
    style V fill:#fdf3e7,stroke:#a8763c
    style A fill:#f4eef8,stroke:#7a5a99
    style TOOL fill:#fff8e1,stroke:#a89550
    style POLICY fill:#fbe9e7,stroke:#b3554a
```

**Why only one tool.** The corpus is the only external state an agent needs, and giving
every agent read access makes the trace hard to reason about. `ExecutionPolicy` refuses
the call rather than trusting the prompt to keep agents in their lane.
