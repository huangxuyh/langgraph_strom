import os
import dashscope
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("DASHSCOPE_API_KEY")
MODEL = "qwen-deep-research"

def deep_research_dialogue():
    # 保持对话历史
    messages = []
    print("欢迎使用 DeepResearch 多轮对话 + 报告生成。输入 'RUN' 则启动最终研究。输入 'EXIT' 退出。\n")

    while True:
        user_input = input("你 (user): ")
        if not user_input.strip():
            continue

        # 如果用户输入 RUN — 则停止对话、启动研究
        if user_input.strip().upper() == "RUN":
            print("\n[系统] 开始运行 DeepResearch，生成完整研究报告 …\n")
            # 发起最终调用
            return call_deep_research(messages)

        if user_input.strip().upper() == "EXIT":
            print("退出。")
            return

        # 否则，把用户输入追加到 messages
        messages.append({"role": "user", "content": user_input})

        # 立即调用一次 DeepResearch，以获取 Clarify / followup 问题／确认阶段
        # 这样用户看到模型的“反问／clarify”可以继续补充
        response = dashscope.Generation.call(
            api_key=API_KEY,
            model=MODEL,
            messages=messages,
            stream=True
        )

        full = ""
        for chunk in response:
            if hasattr(chunk, "output") and chunk.output:
                msg = chunk.output.get("message", {})
                content = msg.get("content", "")
                if content:
                    full += content
                    print(content, end="", flush=True)
        print()  # 换行

        # 将模型回复也加入 history — 方便最终报告时作为 context
        messages.append({"role": "assistant", "content": full})


def call_deep_research(messages):
    # 最终调用，使用历史对话 context 触发研究
    # 这里假设 messages 已经包含 user + assistant 的确认 dialog
    responses = dashscope.Generation.call(
        api_key=API_KEY,
        model=MODEL,
        messages=messages,
        stream=True
    )
    full_output = ""
    for resp in responses:
        if hasattr(resp, "output") and resp.output:
            msg = resp.output.get("message", {})
            content = msg.get("content", "")
            if content:
                full_output += content
                print(content, end="", flush=True)
    print("\n--- 报告结束 ---")
    return full_output


if __name__ == "__main__":
    deep_research_dialogue()
