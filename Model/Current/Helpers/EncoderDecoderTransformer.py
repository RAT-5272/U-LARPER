import torch
import torch.nn as nn

import math

from .MuonTagging import UseMuon


"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                        Embeddings

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class InputEmbeddings(nn.Module):
	"""
	This module is responsible for mapping token IDs to a embeddingDimension-dimensional vector.
	The Embedding layer is randomly initialised and these vectors are learned through training.
	"""
	def __init__(self, embeddingDimension: int, vocabularySize: int):
		"""
		Initialises the class.
		Creates an Embedding layer that maps token IDs to a embeddingDimension-dimensional vector.
		The Embedding layer is randomly initialised and these vectors are learned through training.

		Args:
			embeddingDimension (int): The dimension of any embedding vector produced (how many numbers are used to represent a word / token)
			vocabularySize (int): The total amount of tokens in a tokeniser
		
		Changing ANY of these parameters requires a full retraining of the embeddings
		"""

		super().__init__()

		self.embeddingDimension = embeddingDimension
		self.vocabularySize = vocabularySize

		# Equivalent to an nn.Linear with no bias
		self.embeddings = nn.Embedding(vocabularySize, embeddingDimension)

	def forward(self, x):
		# Multiply embeddings by √embeddingDimension to maintain variance, helps with training stability
		return self.embeddings(x) * math.sqrt(self.embeddingDimension)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                    Positional Encoding

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class SinusoidalPositionalEncoding(nn.Module):

	def __init__(self, embeddingDimension: int, sequenceLength: int, dropout: float):
		"""
		Since transformers process the entire sequence of tokens simultaneously,
		they lack information about the order of tokens.
		This gives them that information.
		
		Uses the formula:
		
		for even:
			Embedding += sin(position / ( 10000^(2i/d) ))
		for odd:
			Embedding += cos(position / ( 10000^(2i/d) ))

		Args:
			embeddingDimension (int): The dimension of any embedding vector (how many numbers are used to represent a word / token)
			sequenceLength (int): The size of the context window; how many tokens the model can attend to
			dropout (float): What percentage of positional encodings to randomly zero
		"""

		super().__init__()

		self.embeddingDimension = embeddingDimension
		self.sequenceLength = sequenceLength
		self.dropout = nn.Dropout(dropout)

		positionalEncodingMatrix = torch.zeros(sequenceLength, embeddingDimension)

		positionVector = torch.arange(0, sequenceLength, dtype = torch.float)
		# Multiplying by this is equivalent to dividing by 10000^(2i/d)
		divisionTerm = torch.exp(torch.arange(0, embeddingDimension, 2).float() * (-math.log(10000.0) / embeddingDimension))

		# Apply sin to even indices and cos to odd indices
		positionalEncodingMatrix[:, 0::2] = torch.sin(positionVector.unsqueeze(1) * divisionTerm)

		positionalEncodingMatrix[:, 1::2] = torch.cos(positionVector.unsqueeze(1) * divisionTerm[:embeddingDimension // 2])
		# Adds an extra dimension to allow it to work with batches, now (1, sequenceLength, embeddingDimension)
		positionalEncodingMatrix = positionalEncodingMatrix.unsqueeze(0)

		# Store the positionalEncodingMatrix without making it learnable
		self.register_buffer("positionalEncodingMatrix", positionalEncodingMatrix)

	def forward(self, x):
		x = (x + (
			self.positionalEncodingMatrix[:, :x.shape[1], :])
		)
		return self.dropout(x)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                    Layer Normalisation

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class LayerNormalisation(nn.Module):
	def __init__(self, embeddingDimension: int, epsilon: float = 10**-4):
		super().__init__()
		self.epsilon = epsilon

		# Both learnable parameters, scale and shift
		self.alpha = nn.Parameter(torch.ones(embeddingDimension))
		self.bias = nn.Parameter(torch.zeros(embeddingDimension))

	def forward(self, x):
		# Calculate mean and variance
		mean = x.mean(dim=-1, keepdim=True)
		variance = x.var(dim=-1, keepdim=True, unbiased=False)
		normalised = (x - mean) * torch.rsqrt(variance + self.epsilon)

		return self.alpha * normalised + self.bias









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                       Feed Forwards

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class FeedForwardsBlock(nn.Module):
	"""
	The Feed Forward (ff) layer is where all the facts and knowledge that the language model knows is stored.
	It is a simple 3 layer MLP where the embedding is expanded by a factor of rougly 4x and then compressed again back to its original size.
	"""
	def __init__(self, embeddingDimension: int, feedForwardsDimension: int, dropout: float):
		"""
		Creates a Feed Forwards (ff) layer, where all the facts and knowledge that the language model knows is stored.
		It is a simple 3 layer MLP where the embedding is expanded by a factor of rougly 4x and then compressed again back to its original size.

		Args:
			embeddingDimension (int): The dimension of any embedding vector (how many numbers are used to represent a word / token)
			feedForwardsDimension (int): How wide the expanded embedding should be
			dropout (float): What percentage of parameters to randomly zero, prevents overfitting
		"""
		super().__init__()

		self.feedForwards = nn.Sequential(
			nn.Linear(embeddingDimension, feedForwardsDimension),
			nn.ReLU(),
			nn.Dropout(dropout),
			nn.Linear(feedForwardsDimension, embeddingDimension)
		)

		UseMuon(self.feedForwards)

	def forward(self, x):
		return self.feedForwards(x)








	
"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                       Attention

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class MultiHeadAttentionBlock(nn.Module):

	def __init__(self, embeddingDimension: int, headCount: int, dropout: float) -> None:
		"""

		TODO: ADD A DESCRIPTION HERE

		Args:
			embeddingDimension (int): How many numbers are used to represent a token
			headCount (int): How many attention heads to use
			dropout (float): What percentage of attention scores to randomly zero
		Raises:
			ValueError: If embeddingDimension is not divisible by headCount
		"""

		super().__init__()

		self.embeddingDimension = embeddingDimension # Embedding vector size
		self.headCount = headCount # Number of heads

		# Make sure embeddingDimension is divisible by the amount of heads
		if embeddingDimension % headCount != 0:
			raise ValueError("embeddingDimension must be divisible by headCount")

		self.headDimension = embeddingDimension // headCount # Dimension of vector seen by each head

		# Wq, Wk, Wv, Wo
		self.queryMatrix = nn.Linear(embeddingDimension, embeddingDimension, bias=False)
		self.keyMatrix = nn.Linear(embeddingDimension, embeddingDimension, bias=False)
		self.valueMatrix = nn.Linear(embeddingDimension, embeddingDimension, bias=False)
		# Exists to transform the combined head outputs back into the correct embedding space
		self.outputMatrix = nn.Linear(embeddingDimension, embeddingDimension, bias=False)

		UseMuon(self.queryMatrix)
		UseMuon(self.keyMatrix)
		UseMuon(self.valueMatrix)
		UseMuon(self.outputMatrix)

		self.dropout = nn.Dropout(dropout)

	@staticmethod
	def ScaledDotProductAttention(query, key, value, mask, dropout: nn.Dropout):
		# Applies the attention formula from the paper

		headDimension = query.shape[-1]

		attentionScores = (query @ key.transpose(-2, -1)) / math.sqrt(headDimension)

		# Write a very large negative number to the masked positions, becomes 0 after softmax
		if mask is not None:
			attentionScores.masked_fill_(
				~mask.bool(),
				torch.finfo(attentionScores.dtype).min
			)

		attentionScores = attentionScores.softmax(dim = -1)

		if dropout is not None:
			attentionScores = dropout(attentionScores)

		# return attention scores which can be used for visualization
		return (attentionScores @ value), attentionScores

	def forward(self, q, k, v, mask):
		query = self.queryMatrix(q)
		key = self.keyMatrix(k)
		value = self.valueMatrix(v)

		# Adds head count and head dimensions and reorganises the matrices, I think
		# Reshape and transporse QKV tensors for MHA. Now (batch, headCount, sequenceLength, headDimension)
		# Allows each attention head to work on their own portion of the embedding dimension separately
		query = query.view(query.shape[0], query.shape[1], self.headCount, self.headDimension).transpose(1, 2)
		key = key.view(key.shape[0], key.shape[1], self.headCount, self.headDimension).transpose(1, 2)
		value = value.view(value.shape[0], value.shape[1], self.headCount, self.headDimension).transpose(1, 2)

		# Calculate attention via SDPA
		x, self.attentionScores = MultiHeadAttentionBlock.ScaledDotProductAttention(query, key, value, mask, self.dropout)
		
		# Combine all the heads outputs together
		x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.headCount * self.headDimension)

		# Finally multiply by the output projection matrix
		return self.outputMatrix(x)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                        Residuals

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class ResidualConnection(nn.Module):
	def __init__(self, embeddingDimension: int, dropout: float):

		super().__init__()

		self.dropout = nn.Dropout(dropout)
		self.layerNorm = LayerNormalisation(embeddingDimension)

	def forward(self, x, sublayer):
		return x + self.dropout(
			sublayer(
				self.layerNorm(x)
			)
		)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                         Encoder

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class EncoderBlock(nn.Module):
	def __init__(self,
	        embeddingDimension: int,
	        selfAttentionBlock: MultiHeadAttentionBlock,
			feedForwardBlock: FeedForwardsBlock,
			dropout: float
		):

		super().__init__()

		self.selfAttentionBlock = selfAttentionBlock
		self.feedForwardBlock = feedForwardBlock
		self.residualConnections = nn.ModuleList([
			ResidualConnection(embeddingDimension, dropout),
			ResidualConnection(embeddingDimension, dropout)
		])

	def forward(self, x, sourceMask):
		x = self.residualConnections[0](x, lambda x: self.selfAttentionBlock(x, x, x, sourceMask))
		x = self.residualConnections[1](x, self.feedForwardBlock)
		return x

class Encoder(nn.Module):
	def __init__(self, embeddingDimension: int, layers: nn.ModuleList):

		super().__init__()

		self.layers = layers
		self.layerNorm = LayerNormalisation(embeddingDimension)

	def forward(self, x, mask):
		for layer in self.layers:
			x = layer(x, mask)
		
		return self.layerNorm(x)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                         Decoder

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class DecoderBlock(nn.Module):
	def __init__(self,
	        embeddingDimension: int,
	        selfAttentionBlock: MultiHeadAttentionBlock,
	        crossAttentionBlock: MultiHeadAttentionBlock,
			feedForwardBlock: FeedForwardsBlock,
			dropout: float
		):

		super().__init__()

		self.selfAttentionBlock = selfAttentionBlock
		self.crossAttentionBlock = crossAttentionBlock
		self.feedForwardBlock = feedForwardBlock
		self.residualConnections = nn.ModuleList([
			ResidualConnection(embeddingDimension, dropout),
			ResidualConnection(embeddingDimension, dropout),
			ResidualConnection(embeddingDimension, dropout)
		])

	def forward(self, x, encoderOutput, sourceMask, targetMask):
		# Masked self-attention, the decoder can only attend to previous target tokens.
		x = self.residualConnections[0](
			x,
			lambda x: self.selfAttentionBlock(
				x, x, x, targetMask
			)
		)

		# Cross-attention
		# → Queries come from the decoder.
		# → Keys and values come from the encoder.
		x = self.residualConnections[1](
			x,
			lambda x: self.crossAttentionBlock(
				x, encoderOutput, encoderOutput, sourceMask
			)
		)

		# Feed-forward network
		x = self.residualConnections[2](
			x,
			self.feedForwardBlock
		)

		return x

class Decoder(nn.Module):
	def __init__(self, features: int, layers: nn.ModuleList):
		super().__init__()
		self.layers = layers
		self.layerNorm = LayerNormalisation(features)

	def forward(self, x, encoderOutput, sourceMask, targetMask):
		for layer in self.layers:
			x = layer(x, encoderOutput, sourceMask, targetMask)
		
		return self.layerNorm(x)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                    Projection Layer

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class ProjectionLayer(nn.Module):
	def __init__(self, embeddingDimension: int, vocabularySize: int):
		super().__init__()

		# Does NOT use Muon
		self.projectionLayer = nn.Linear(embeddingDimension, vocabularySize)

	def forward(self, x):
		return self.projectionLayer(x)









"""

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

                Encoder-Decoder Transformer

[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

"""

class EncoderDecoderTransformer(nn.Module):
	def __init__(self,
		sourceVocabularySize: int,
		targetVocabularySize: int,
	
		sourceSequenceLength: int,
		targetSequenceLength: int,
	
		embeddingDimension: int = 512,
	
		encoderBlockCount: int = 6,
		decoderBlockCount: int = 6,
	
		attentionHeadCount: int = 8,
		
		feedForwardsDimension: int = 2048,
	
		dropout: float = 0.1
	):
		super().__init__()

		# Create the embedding layers
		sourceEmbedding = InputEmbeddings(embeddingDimension, sourceVocabularySize)
		targetEmbedding = InputEmbeddings(embeddingDimension, targetVocabularySize)
	
		# Create the positional encoding layers
		sourcePositionalEncoding = SinusoidalPositionalEncoding(embeddingDimension, sourceSequenceLength, dropout)
		targetPositionalEncoding = SinusoidalPositionalEncoding(embeddingDimension, targetSequenceLength, dropout)

		# Create the encoder blocks
		encoderBlocks = []
		for i in range(encoderBlockCount):
			encoderSelfAttentionBlock = MultiHeadAttentionBlock(embeddingDimension, attentionHeadCount, dropout)
			feedForwardBlock = FeedForwardsBlock(embeddingDimension, feedForwardsDimension, dropout)
			encoderBlock = EncoderBlock(embeddingDimension, encoderSelfAttentionBlock, feedForwardBlock, dropout)
			encoderBlocks.append(encoderBlock)
	
		# Create the decoder blocks
		decoderBlocks = []
		for i in range(decoderBlockCount):
			decoderSelfAttentionBlock = MultiHeadAttentionBlock(embeddingDimension, attentionHeadCount, dropout)
			decoderCrossAttentionBlock = MultiHeadAttentionBlock(embeddingDimension, attentionHeadCount, dropout)
			feedForwardBlock = FeedForwardsBlock(embeddingDimension, feedForwardsDimension, dropout)
			decoderBlock = DecoderBlock(embeddingDimension, decoderSelfAttentionBlock, decoderCrossAttentionBlock, feedForwardBlock, dropout)
			decoderBlocks.append(decoderBlock)

		# Create the encoder and decoder
		encoder = Encoder(embeddingDimension, nn.ModuleList(encoderBlocks))
		decoder = Decoder(embeddingDimension, nn.ModuleList(decoderBlocks))
		
		# Create the projection layer
		projectionLayer = ProjectionLayer(embeddingDimension, targetVocabularySize)

		self.encoder = encoder
		self.decoder = decoder

		self.sourceEmbedding = sourceEmbedding
		self.targetEmbedding = targetEmbedding

		self.sourcePositionalEncoding = sourcePositionalEncoding
		self.targetPositionalEncoding = targetPositionalEncoding

		self.projectionLayer = projectionLayer

		# Initialize the parameters
		for parameter in self.parameters():
			if parameter.dim() > 1:
				nn.init.xavier_uniform_(parameter)

	def Encode(self, source, sourceMask):
		source = self.sourceEmbedding(source)
		source = self.sourcePositionalEncoding(source)
		return self.encoder(source, sourceMask)

	def Decode(self, encoderOutput: torch.Tensor, sourceMask: torch.Tensor, target: torch.Tensor, targetMask: torch.Tensor):
		target = self.targetEmbedding(target)
		target = self.targetPositionalEncoding(target)
		return self.decoder(target, encoderOutput, sourceMask, targetMask)

	def Project(self, x):
		return self.projectionLayer(x)