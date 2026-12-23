use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, Initializer};
use burn::tensor::{Device, Int, Tensor};

#[derive(Module, Debug)]
pub struct CbowModel {
    // Continuous Bag of Words Model
    // target_embeddings: embeddings for the target/center words
    // context_embeddings: embeddings for the surrounding words
    pub target_embeddings: Embedding,
    pub context_embeddings: Embedding,
}

impl CbowModel {
    pub fn new(vocab_size: usize, embedding_dim: usize, device: &Device) -> Self {
        // create the target embeddings and context embeddings
        let init = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };
        Self {
            target_embeddings: EmbeddingConfig::new(vocab_size, embedding_dim)
                .with_initializer(init.clone())
                .init(device),
            context_embeddings: EmbeddingConfig::new(vocab_size, embedding_dim)
                .with_initializer(init.clone())
                .init(device),
        }
    }

    pub fn context_mean(&self, context_ids: Tensor<2, Int>) -> Tensor<3> {
        self.context_embeddings.forward(context_ids).mean_dim(1)
    }

    pub fn logits(&self, target_ids: Tensor<2, Int>, context_mean: Tensor<3>) -> Tensor<2> {
        let target = self.target_embeddings.forward(target_ids);
        let seq = target.dims()[1];
        let context = context_mean.repeat_dim(1, seq);
        (target * context).sum_dim(2).squeeze_dim::<2>(2)
    }

    pub fn forward(&self, target_ids: Tensor<2, Int>, context_ids: Tensor<2, Int>) -> Tensor<2> {
        let cm = self.context_mean(context_ids);
        self.logits(target_ids, cm)
    }
}
