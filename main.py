import os
from typing import Dict, List, TypedDict

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI


load_dotenv()


class GraphState(TypedDict):
    messages: List[Dict[str, str]]


def build_graph(client: AsyncOpenAI, model: str):
    async def agent_node(state: GraphState) -> GraphState:
        response = await client.responses.create(
            model=model,
            input=state["messages"],
        )
        reply = getattr(response, "output_text", "") or ""
        return {"messages": state["messages"] + [{"role": "assistant", "content": reply}]}

    graph = StateGraph(GraphState)
    graph.add_node("agent", agent_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile()


def create_app() -> Flask:
    openai_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-5.3-codex")

    if not openai_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment.")

    client = AsyncOpenAI(api_key=openai_key)
    graph = build_graph(client, model)

    app = Flask(__name__)
    app.config["graph"] = graph

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat")
    async def chat():
        payload = request.get_json(silent=True) or {}
        message = (payload.get("message") or "").strip()
        messages = payload.get("messages")

        if messages is None:
            if not message:
                return jsonify({"error": "message is required"}), 400
            messages = [{"role": "user", "content": message}]

        state = {"messages": messages}
        result = await app.config["graph"].ainvoke(state)
        reply = result["messages"][-1]["content"] if result.get("messages") else ""
        return jsonify({"reply": reply, "messages": result.get("messages", [])})

    return app


def main() -> None:
    app = create_app()
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    app.run(host=host, port=port)


if __name__ == "__main__":
    main()
