import os
from typing import Dict, List, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import AsyncOpenAI
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters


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


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    await update.message.reply_text("Send me anything and I'll reply using OpenAI.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    user_text = update.message.text.strip()
    if not user_text:
        return

    graph = context.application.bot_data["graph"]
    state = {"messages": [{"role": "user", "content": user_text}]}

    result = await graph.ainvoke(state)
    reply = result["messages"][-1]["content"] if result.get("messages") else ""
    await update.message.reply_text(reply or "(empty response)")


def main() -> None:
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN")
    openai_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-5.3-codex")

    if not telegram_token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in environment.")
    if not openai_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment.")

    client = AsyncOpenAI(api_key=openai_key)
    graph = build_graph(client, model)

    app = Application.builder().token(telegram_token).build()
    app.bot_data["graph"] = graph

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    app.run_polling()


if __name__ == "__main__":
    main()
