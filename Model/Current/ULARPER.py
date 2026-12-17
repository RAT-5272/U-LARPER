"""
U-LARPER Public API
======================

The main entry point for interacting with U-LARPER.

Provides access to model components, configuration,
training, saving, loading and inference.

Submodules: (Packaged with this import)
-------
* **Config:** Holds all configuration classes for various parts of the architecture.

Classes:
-------
* **ULARPER: Main interface for the U-LARPER architecture.


"""

import torch as _torch

# Text encoding
from .Encoders.Text.Tokeniser import Tokeniser as _TextTokeniser
from .Encoders.Text.ChatFormat import ChatFormatter as _ChatFormatter
# Helpers
from .Helpers.EncoderDecoderTransformer import (
	EncoderDecoderTransformer as _EncoderDecoderTransformer
)

from .Helpers.EmbeddingProjectionMLP import (
	EmbeddingProjectionMLP as _EmbeddingProjectionMLP,
	EmbeddingProjectionResidualMLP as _EmbeddingProjectionResidualMLP
)

from .Helpers.MuonTagging import UseMuon as _UseMuon

from . import Config


from pathlib import Path as _Path
import copy as _copy





class ULARPER:
	"""
	
	"""
	def __init__(self,
		# textChunkerConfig: TextChunkerConfig = TextChunkerConfig(),
			textTokeniserConfig: Config.TextTokeniserConfig = Config.TextTokeniserConfig(),
			textEncoderConfig: Config.TextEncoderConfig = Config.TextEncoderConfig()
		):
		"""
		
		"""

		self.device = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")

		self.textTokeniserConfig = textTokeniserConfig
		#self.textChunkerConfig = textChunkerConfig
		self.textEncoderConfig = textEncoderConfig

		self.textTokeniser = _TextTokeniser()

		self.textEncoder = _EncoderDecoderTransformer(
			sourceVocabularySize=textTokeniserConfig.tokenCount,
			targetVocabularySize=textTokeniserConfig.tokenCount,
			sourceSequenceLength=textEncoderConfig.contextLength,
			targetSequenceLength=textEncoderConfig.maxOutputLength,

			embeddingDimension=textEncoderConfig.embeddingDimension,
			feedForwardsDimension=textEncoderConfig.feedForwardsDimension,

			encoderBlockCount=textEncoderConfig.encoderCount,
			decoderBlockCount=textEncoderConfig.decoderCount,

			attentionHeadCount=textEncoderConfig.attentionHeadCount,

			dropout=textEncoderConfig.dropout
		)

		self.temporaryTextDecoder = None




	"""
	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

						Training Stuff

	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]
	"""

	def TrainTokeniser(self, trainingConfig: Config.TrainingConfig = Config.TrainingConfig()):
		self.tokeniser

	def TrainTextEncoder(self, trainingConfig: Config.TextEncoderPretrainingConfig = Config.TextEncoderPretrainingConfig()):
		def _GetMaskingProbability(progress: float) -> tuple[float, float]:
			def Smoothstep(t: float) -> float:
				t = max(0.0, min(t, 1.0))
				return t * t * (3.0 - 2.0 * t)

			if trainingConfig.maskingRegime is None: raise ValueError("maskingRegime cannot be None")
			if len(trainingConfig.maskingRegime) == 0: raise ValueError("maskingRegime must have samples populating it")

			progress = max(0.0, min(progress, 1.0))

			samples = sorted(trainingConfig.maskingRegime, key=lambda s: s[0])

			# Validate samples
			previousEnd = 0
			for start, width, value, standardDeviation in samples:
				if width < 0 or not (0 <= start and start <= 1): raise ValueError("Invalid sample position or width")
				if not 0 <= value <= 1: raise ValueError("Masking percentage must be between 0 and 1")
				if start < previousEnd: raise ValueError("Masking samples cannot overlap")
				if standardDeviation < 0: raise ValueError("Masking sample cannot have a standard deviation below 0")

				previousEnd = start + width

			# Before first sample
			if progress <= samples[0][0]:
				return samples[0][2], samples[0][3]

			# Regular samples
			for start, width, value, standardDeviation in samples:
				end = start + width
				if start <= progress and progress <= end:
					return value, standardDeviation

			# Gaps between samples
			for i in range(len(samples) - 1):
				startA, widthA, valueA = samples[i]
				startB, widthB, valueB = samples[i + 1]

				endA = startA + widthA
				if endA <= progress <= startB:
					t = (progress - endA) / (startB - endA)
					t = Smoothstep(t)

					return valueA + (valueB - valueA) * t

			# After the final sample
			return samples[-1][2], samples[-1][3]


		temporaryTextDecoder = _EncoderDecoderTransformer(
			sourceVocabularySize=self.textTokeniserConfig.tokenCount,
			targetVocabularySize=self.textTokeniserConfig.tokenCount,
			sourceSequenceLength=self.textEncoderConfig.maxOutputLength,
			targetSequenceLength=self.textEncoderConfig.contextLength,
	
			embeddingDimension=int(self.textEncoderConfig.embeddingDimension/2),
			feedForwardsDimension=int(self.textEncoderConfig.feedForwardsDimension/2),
	
			encoderBlockCount=int(self.textEncoderConfig.encoderCount * 2/3),
			decoderBlockCount=int(self.textEncoderConfig.decoderCount * 2/3),
	
			attentionHeadCount=int(int(self.textEncoderConfig.embeddingDimension/2) / (self.textEncoderConfig.embeddingDimension/self.textEncoderConfig.attentionHeadCount)),
	
			dropout=self.textEncoderConfig.dropout
		)

	def TrainModel()





	"""
	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

							Inference

	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]
	"""

	def GenerateResponse(self):
		self.textEncoder.eval()

		self.textTokeniser.Tokenise()
		

"""
ꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞ
NOTE TO SELF: Don't expose something like model.Encoder.Train(data) as the default,
expose all things like that then add a model.Train(pretraining, postTraining) or something like that does all those in order.

"""