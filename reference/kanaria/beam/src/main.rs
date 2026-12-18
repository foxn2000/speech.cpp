//! Runs Parapper's modified beam search for Kanaria on an encoder's output, as Parapper's Accurate mode decodes it:
//! the search of parapper-models with Kanaria's configuration (reazon::beam_config() without hotwords), over the
//! official decoder and joiner through ONNX Runtime, each two-token context's decoder output computed alone and
//! cached as Parapper's CachedUnique batching does, and the joiner run once per frame on the unique contexts.
//!
//! usage: kanaria-beam <libonnxruntime> <decoder.onnx> <joiner.onnx> <encoded.f32> <frames> <beam>
//!
//! encoded.f32 holds the encoder's output, [frames, 512] little-endian float32. It prints one JSON object: the
//! hypotheses best first, each with its score, tokens and the frames they were emitted on, and the network's
//! evaluations, the frames and unique contexts of each joiner run.

use std::collections::HashMap;
use std::fs;

use anyhow::{Context, Result, anyhow, bail};
use ort::session::Session;
use ort::value::Tensor;
use parapper_models::decoder::rnnt::{
    StatelessRnntBeamConfig, StatelessRnntNetwork, modified_beam_search_stateless_with_config,
};

const ENCODER_DIM: usize = 512;
const VOCAB_SIZE: usize = 5238;
const BLANK_ID: usize = 0;
/// KANARIA.initial_context in crates/parapper-models/src/asr/contracts.rs.
const INITIAL_CONTEXT: [i64; 2] = [-1, 0];

struct Network {
    decoder: Session,
    joiner: Session,
    cache: HashMap<[i64; 2], Vec<f32>>,
    evaluations: usize,
}

impl Network {
    fn decoder_output(&mut self, context: [i64; 2]) -> Result<Vec<f32>> {
        if let Some(values) = self.cache.get(&context) {
            return Ok(values.clone());
        }
        let input = Tensor::from_array((vec![1_i64, 2], context.to_vec()))?;
        let outputs = self.decoder.run(ort::inputs!["y" => input])?;
        let (_, values) = outputs
            .get("decoder_out")
            .ok_or_else(|| anyhow!("the decoder did not return decoder_out"))?
            .try_extract_tensor::<f32>()?;
        let values = values.to_vec();
        self.cache.insert(context, values.clone());
        Ok(values)
    }
}

impl StatelessRnntNetwork for Network {
    fn logits(&mut self, encoder_frame: &[f32], contexts: &[[i64; 2]]) -> Result<Vec<f32>> {
        let mut unique: Vec<[i64; 2]> = Vec::new();
        let mut rows = Vec::with_capacity(contexts.len());
        for &context in contexts {
            let row = unique.iter().position(|&c| c == context).unwrap_or_else(|| {
                unique.push(context);
                unique.len() - 1
            });
            rows.push(row);
        }
        let mut decoder_values = Vec::with_capacity(unique.len() * ENCODER_DIM);
        for &context in &unique {
            decoder_values.extend(self.decoder_output(context)?);
        }
        let encoder_values: Vec<f32> = (0..unique.len()).flat_map(|_| encoder_frame.iter().copied()).collect();
        let batch = unique.len() as i64;
        let outputs = self.joiner.run(ort::inputs![
            "encoder_out" => Tensor::from_array((vec![batch, ENCODER_DIM as i64], encoder_values))?,
            "decoder_out" => Tensor::from_array((vec![batch, ENCODER_DIM as i64], decoder_values))?,
        ])?;
        let (_, logits) = outputs
            .get("logit")
            .ok_or_else(|| anyhow!("the joiner did not return logit"))?
            .try_extract_tensor::<f32>()?;
        self.evaluations += unique.len();
        let mut expanded = Vec::with_capacity(contexts.len() * VOCAB_SIZE);
        for row in rows {
            expanded.extend_from_slice(&logits[row * VOCAB_SIZE..(row + 1) * VOCAB_SIZE]);
        }
        Ok(expanded)
    }
}

fn session(path: &str) -> Result<Session> {
    Session::builder()?
        .with_intra_threads(1)
        .map_err(|error| anyhow!("cannot set the threads of {path}: {error}"))?
        .with_inter_threads(1)
        .map_err(|error| anyhow!("cannot set the threads of {path}: {error}"))?
        .commit_from_file(path)
        .with_context(|| format!("cannot load {path}"))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 7 {
        bail!("usage: kanaria-beam <libonnxruntime> <decoder.onnx> <joiner.onnx> <encoded.f32> <frames> <beam>");
    }
    ort::init_from(&args[1])?.with_name("kanaria-beam").with_telemetry(false).commit();
    let frames: usize = args[5].parse()?;
    let beam: usize = args[6].parse()?;
    let bytes = fs::read(&args[4])?;
    if bytes.len() != frames * ENCODER_DIM * 4 {
        bail!("{} holds {} bytes, not {frames} frames of {ENCODER_DIM}", args[4], bytes.len());
    }
    let encoded: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut network = Network { decoder: session(&args[2])?, joiner: session(&args[3])?, cache: HashMap::new(), evaluations: 0 };
    let mut config = StatelessRnntBeamConfig::model_reference(beam, BLANK_ID);
    config.initial_context = INITIAL_CONTEXT;
    let hypotheses = modified_beam_search_stateless_with_config(&mut network, &encoded, frames, ENCODER_DIM, VOCAB_SIZE, BLANK_ID, config)?;
    let listed: Vec<String> = hypotheses
        .iter()
        .map(|h| {
            let ids: Vec<String> = h.token_ids.iter().map(ToString::to_string).collect();
            let at: Vec<String> = h.timestamps.iter().map(ToString::to_string).collect();
            format!("{{\"score\":{:e},\"ids\":[{}],\"frames\":[{}]}}", h.score, ids.join(","), at.join(","))
        })
        .collect();
    println!("{{\"hypotheses\":[{}],\"joiner_evaluations\":{},\"decoder_contexts\":{}}}", listed.join(","), network.evaluations, network.cache.len());
    Ok(())
}
