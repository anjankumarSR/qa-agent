import os
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
from agent import root_agent

app = FastAPI(title="QA Agent API")

# Session service (in-memory for simplicity)
session_service = InMemorySessionService()

APP_NAME = "qa_agent_app"
USER_ID = "default_user"


@app.get("/")
async def health_check():
    return {"status": "ok", "agent": "QA Agent", "model": "gemini-2.0-flash"}


@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()

    if not question:
        return JSONResponse(
            status_code=400,
            content={"error": "Missing 'question' field in request body"}
        )

    try:
        # Create a new session for each request
        session = await session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
        )

        runner = Runner(
            agent=root_agent,
            app_name=APP_NAME,
            session_service=session_service,
        )

        user_message = Content(role="user", parts=[Part(text=question)])

        answer = ""
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session.id,
            new_message=user_message,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                answer = event.content.parts[0].text
                break

        return {"question": question, "answer": answer}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
