"""
U-LARPER Public API
======================

The main entry point for interacting with U-LARPER.

Provides access to model components, configuration,
training, saving, loading and inference.

Submodules (Packaged with this import)
-------
* ``Config``: Holds all configuration classes for various parts of the architecture.

Classes
-------
* ``ULARPER``: Main interface for the U-LARPER architecture.


"""

# Text encoding
from .Encoders.Text.Tokeniser import Tokeniser as _Tokeniser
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

		self.textTokeniserConfig = textTokeniserConfig
		#self.textChunkerConfig = textChunkerConfig
		self.textEncoderConfig = textEncoderConfig

		self.tokeniser = _Tokeniser()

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

		self.temporaryTextDecoder = _EncoderDecoderTransformer(
			sourceVocabularySize=textTokeniserConfig.tokenCount,
			targetVocabularySize=textTokeniserConfig.tokenCount,
			sourceSequenceLength=textEncoderConfig.maxOutputLength,
			targetSequenceLength=textEncoderConfig.contextLength,

			embeddingDimension=int(textEncoderConfig.embeddingDimension/2),
			feedForwardsDimension=int(textEncoderConfig.feedForwardsDimension/2),

			encoderBlockCount=int(textEncoderConfig.encoderCount * 2/3),
			decoderBlockCount=int(textEncoderConfig.decoderCount * 2/3),

			attentionHeadCount=int(int(textEncoderConfig.embeddingDimension/2) / (textEncoderConfig.embeddingDimension/textEncoderConfig.attentionHeadCount)),

			dropout=textEncoderConfig.dropout
		)

	"""
	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]

				     	  Training Stuff

	[Ꝟ ———————————————————————————————————————————————————— Ꝟ]
	"""

	def TrainTokeniser(trainingConfig: Config.TrainingConfiguration = Config.TrainingConfiguration()):
		self.tokeniser

	def TrainTextEncoder(trainingConfig: Config.TrainingConfiguration = Config.TrainingConfiguration()):

	def TrainModel()

		

"""
ꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞꝞ
NOTE TO SELF: Don't expose something like model.Encoder.Train(data) as the default,
expose all things like that then add a model.Train(pretraining, postTraining) or something like that does all those in order.

"""