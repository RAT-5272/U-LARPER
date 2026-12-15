"""
U-LARPER Configuration
======================

Holds all configuration dataclasses.

Classes
-------

* ``TextTokeniserConfig``: Configuration for the text tokeniser.
* ``TextChunkerConfig``: Configuration for the text chunker.
* ``TextEncoderConfig``: Configuration for the text encoder.
"""

from dataclasses import dataclass as _dataclass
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
class TrainingConfiguration:
	trainTokeniser: bool = True

	trainTextEncoder: bool = True
	useTemporaryTextDecoder: bool = True