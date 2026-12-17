"""
U-LARPER Configuration
======================

Holds all configuration dataclasses.

Classes:
-------

* **TextTokeniserConfig**: Configuration for the text tokeniser.
* **TextChunkerConfig**: Configuration for the text chunker.
* **TextEncoderConfig**: Configuration for the text encoder.
"""

from dataclasses import dataclass as _dataclass
from dataclasses import field as _field
from pathlib import Path as _Path

@_dataclass
class TextTokeniserConfig:
	"""
	Args:
		tokenCount (int = 16384): The final vocabulary size of the trained tokeniser
		tokeniserSavePath (_Path = _Path("ModelSave/TextTokeniser/")): adadad
	"""
	tokenCount: int = 16384
	tokeniserSavePath: _Path = _Path("ModelSave/TextTokeniser/")
	

@_dataclass
class TextChunkerConfig:
	contextLength: int = 1536

	embeddingDimension: int = 96
	feedForwardsDimension: int = 384

	encoderCount: int = 3

	attentionHeadCount: int = 8

	dropout: float = 0.1

@_dataclass
class TextEncoderConfig:
	contextLength: int = 1024
	maxOutputLength: int = 1024

	embeddingDimension: int = 256
	feedForwardsDimension: int = 1024

	encoderCount: int = 4
	decoderCount: int = 3

	attentionHeadCount: int = 16

	dropout: float = 0.1

@_dataclass
class LatentReasoningCoreConfig:
	latentSlotCount_Visible: int = 256
	latentSlotCount_Private: int = 64
	latentDimension: int = 256

	maxRefinementSteps: int = 20









@_dataclass
class TextEncoderPretrainingConfig:
	"""
	
	Args:
		shouldTrain (bool = True): Whether to train the text encoder or not, false will simply skip the text encoder in the pipeline and use a saved model.
		useTemporaryDecoder (bool = True): Whether to train a smaller temporary decoder model, (probably) improves training stability and embedding quality at the cost of higher VRAM usage and more compute requirements.
		maskingRegime (list[tuple[float, float, float, float]] = default maskingRegime): A list of (startPercentage, width, maskingPercentage, standardDeviation) that the model uses to mask random tokens during training. Each sample has a starting percentage and a width, values between sample ranges use smoothstep interpolation. The masking percentage is created using gaussian noise with a mean of maskingPercentage and a standard deviation of standardDeviation.
		spanMaskingPercentage (float = 0.8): What percentage of masked tokens are spans (multiple tokens sequentially). The compliment of this (1-x) is the percentage of masked tokens that are completely randomly masked.
		spanMaskingWidth (int = 6): The average length of masked spans. Uses a gaussian noise function to determine the length of individual spans with a mean of spanMaskingWidth and standard deviation of spanMaskingWidth/2. Repeats this until reaches the spanMaskingPercentage target.
	"""

	shouldTrain: bool = True
	useTemporaryDecoder: bool = True

	maskingRegime: list[tuple[float, float, float, float]] = _field(default_factory=lambda: [
		(0.00, 0.00,  0.10, 0.02), # Starting point: 10%
		(0.05, 0.05,  0.25, 0.04), # 5-10%: 30%
		(0.25, 0.45,  0.40, 0.08), # 25-70%: 50%
		(0.80, 0.20,  0.30, 0.10)  # 80-100%: 30%
	])
	spanMaskingPercentage: float = 0.8
	spanMaskingWidth: int = 6


	


@_dataclass
class TrainingConfig:
	trainTokeniser: bool = True

	textEncoderConfig: TextEncoderPretrainingConfig = TextEncoderPretrainingConfig()










@_dataclass
class ResponseConfig:
	maxOutputTokens: int = -1