import torch
import torch.nn as nn

import math

from .MuonTagging import UseMuon

class PredictionHead(nn.Module):
	"""
	Creates a prediction head.
	"""
	def __init__(
			self,
			inputDimension: int, outputFeatures: int,
			activationFunction: nn.Module = nn.Sigmoid
		):
		"""
		Creates a prediction head layer.
	
		Args:
			inputDimension (int): The size of the dimension of the input vector
			outputFeatures (int): The size of the dimension of the output vector
			activationFunction (nn.Module = nn.Sigmoid): What activation function the output features use
		Raises:
			ValueError: If any of the dimensions are negative or zero
		"""
		super().__init__()

		if inputDimension < 1 or outputFeatures < 1:
			raise ValueError("Dimensions must be positive")


		"""
		[Ꝟ Create layers Ꝟ]
		"""

		self.linear = nn.Linear(inputDimension, outputFeatures)
		UseMuon(self.linear)

		self.activationFunction = activationFunction
		

	def forward(self, x):
		return self.activationFunction(self.linear(x))