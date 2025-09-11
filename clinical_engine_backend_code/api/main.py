from fastapi import FastAPI
from api.routers import drugs, interactions
from api.routers import nlp as nlp_router  
from api.routers import recommendations

app = FastAPI(
    title="Clinical Engine API",
    version="1.0.0",
    description="REST API for drugs and drug interactions"
)

@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}

app.include_router(drugs.router)
app.include_router(interactions.router)
app.include_router(nlp_router.router)
app.include_router(recommendations.router)
