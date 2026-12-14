"""
The API file for the whole U-LARPER model.
Reveals things like creating and training individual parts of the model, saving, loading, inference, and more.
Will be detailed further when it's actually needed.
"""

from dataclasses import dataclass

@dataclass
class TextEncoderConfig:
	pass

"""
	# Text Encoder
	TEXT_TOKEN_COUNT: int      = 1024
	TEXT_EMBEDDING_DIM: int    = 128

	# Image Encoder
	IMAGE_PATCH_RES: int       = 6
	IMAGE_PATCH_DIM: int       = 256

	# Encoders
	SHARED_EMBEDDING_DIM: int  = 384


	# Reasoning Core
	LATENT_SLOT_COUNT: int     = 64
	LATENT_SLOT_DIMENSION: int = 384
"""