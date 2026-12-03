//! Deterministic HTTP fixture for SDK compatibility tests; no model or GPU.
//! cargo run -p apxinf-serving --example tool_protocol_fixture -- xml 18090
use apxinf_serving::{
    router, ApiConfig, ApiError, ChatEngine, EngineOutput, EngineRequest, WorkerClient,
};
use serde_json::Value;

struct Fixture {
    json: bool,
}

impl ChatEngine for Fixture {
    fn complete(&mut self, request: EngineRequest) -> Result<EngineOutput, ApiError> {
        let text = if request
            .messages
            .last()
            .is_some_and(|message| message.role == "tool")
        {
            let message = request.messages.last().unwrap();
            let id = message.tool_call_id.as_deref().unwrap();
            let call = request
                .messages
                .iter()
                .filter_map(|m| m.tool_calls.as_ref())
                .flatten()
                .find(|call| call.id == id)
                .ok_or_else(|| {
                    ApiError::invalid("missing matching tool call", Some("messages".into()))
                })?;
            let arguments: Value = serde_json::from_str(&call.function.arguments)
                .map_err(|e| ApiError::invalid(e.to_string(), Some("messages".into())))?;
            if arguments != serde_json::json!({"id":"5000"}) {
                return Err(ApiError::internal("tool history changed argument types"));
            }
            "Lookup complete: item 5000 is available.".to_owned()
        } else if request.tools.is_empty() {
            "Hello from ApxInf.".to_owned()
        } else if self.json {
            r#"<tool_call>{"name":"lookup","arguments":{"id":"5000"}}</tool_call>"#.to_owned()
        } else {
            "<tool_call><function=lookup><parameter=id>5000</parameter></function></tool_call>"
                .to_owned()
        };
        Ok(EngineOutput {
            text,
            prompt_tokens: 9,
            reused_prompt_tokens: 0,
            completion_tokens: 10,
            hit_length: false,
            ttft_ms: None,
            tpot_ms: None,
            generation_tps: None,
            total_latency_ms: None,
        })
    }

    fn complete_stream(
        &mut self,
        request: EngineRequest,
        on_text: &mut dyn FnMut(&str) -> bool,
    ) -> Result<EngineOutput, ApiError> {
        let output = self.complete(request)?;
        for character in output.text.chars() {
            if !on_text(&character.to_string()) {
                break;
            }
        }
        Ok(output)
    }
}

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let format = args.next().unwrap_or_else(|| "xml".into());
    assert!(matches!(format.as_str(), "xml" | "json"));
    let port: u16 = args
        .next()
        .unwrap_or_else(|| "18090".into())
        .parse()
        .unwrap();
    let worker = WorkerClient::spawn(4, move || {
        Ok(Box::new(Fixture {
            json: format == "json",
        }) as Box<dyn ChatEngine>)
    });
    while !worker.ready() {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    let app = router(
        ApiConfig {
            served_model_name: "protocol-fixture".into(),
            max_output_tokens: 1024,
        },
        worker,
    );
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .unwrap();
    println!("protocol fixture listening on http://127.0.0.1:{port}/v1");
    axum::serve(listener, app).await.unwrap();
}
