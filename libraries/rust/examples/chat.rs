//! cargo run --example chat -- model.atse "Why is the sky blue?"
use std::io::Write;

use atse_engine::{Model, Options, Piece};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (path, question) = (args.next().ok_or("which model file?")?, args.next().unwrap_or("Why is the sky blue?".into()));
    let model = Model::load(path, &Options::default())?;
    let mut answer = model.send(&json!({"messages": [{"role": "user", "content": question}], "max_tokens": 500, "thinking": false}))?;
    for piece in &mut answer {
        if let Piece::Text(t) = piece? {
            print!("{t}");
            std::io::stdout().flush()?;
        }
    }
    println!("\n{}", answer.result().unwrap_or_default());
    Ok(())
}
