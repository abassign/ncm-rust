//! Minimal HTTP API around the generator.
//!
//! * `GET  /`          -> small web UI (no build step, no external assets)
//! * `GET  /health`    -> `{"status":"ok"}`
//! * `GET  /info`      -> model/checkpoint description
//! * `POST /generate`  -> `{"samples":[{"output": "...", "raw_ids": [...]}]}`

use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use crate::api::GenerateRequest;
use crate::pipeline::Pipeline;

const INDEX_HTML: &str = include_str!("../ui/index.html");

#[derive(Clone)]
struct AppState {
    pipeline: Arc<Pipeline>,
}

pub async fn serve(pipeline: Pipeline, addr: &str) -> Result<()> {
    let state = AppState {
        pipeline: Arc::new(pipeline),
    };
    let app = Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/info", get(info))
        .route("/generate", post(generate))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("cannot bind {addr}"))?;
    let local = listener.local_addr()?;
    eprintln!("NCM API listening on http://{local}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("http server error")?;
    Ok(())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut terminate) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = terminate.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
    eprintln!("\nshutting down");
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn health() -> Json<serde_json::Value> {
    Json(json!({"status": "ok"}))
}

async fn info(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(json!(state.pipeline.info()))
}

async fn generate(State(state): State<AppState>, Json(req): Json<GenerateRequest>) -> Response {
    let params = match state.pipeline.resolve_params(&req) {
        Ok(params) => params,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("{err:#}")})),
            )
                .into_response();
        }
    };
    let pipeline = state.pipeline.clone();
    match tokio::task::spawn_blocking(move || pipeline.run_generate(&params)).await {
        Ok(Ok(response)) => Json(response).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("{err:#}")})),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("generation task failed: {err}")})),
        )
            .into_response(),
    }
}
