import torch
import torch.nn as nn

import math

from .MuonTagging import UseMuon


class EmbeddingProjectionMLP(nn.Module):
	"""
	Creates an MLP to translate embeddings across dimensions and embedding spaces.
	"""
	def __init__(
			self,
			inputDimension: int, outputDimension: int, hiddenCount: int | None = None
		):
		"""
		Creates an MLP model.
	
		Args:
			inputDimension (int): The size of the dimension of the input vector
			outputDimension (int): The size of the dimension of the output vector
			hiddenCount (int | None = None): The amount of hidden layers to use, min 1, if None is calculated (NOT SET TO 0)
		Raises:
			ValueError: If any of the dimensions are negative or zero
			ValueError: If hiddenCount set to a number less than 1
		"""
		super().__init__()

		if inputDimension < 1 or outputDimension < 1:
			raise ValueError("Dimensions must be positive")


		"""
		[Ꝟ Calculate / find hidden layer count Ꝟ]
		"""

		if hiddenCount is not None:
			hiddenCount = round(hiddenCount)

			if hiddenCount < 1:
				raise ValueError("hiddenCount must be a number greater than or equal to 1")

		else:
			# Get the absolute projection ratio, 4096 → 1024 is treated the same as 1024 → 4096 (4x)
			projectionRatio = inputDimension / outputDimension
			if projectionRatio < 1: projectionRatio = 1 / projectionRatio

			# min{⌈ √1.6x ⌉, 10} rough untested equation to estimate layer count from projection ratio
			hiddenCount = min(math.ceil(1.6 * math.sqrt(projectionRatio)), 10)

		"""
		[Ꝟ Calculate hidden dimension sizes Ꝟ]
		"""

		# Use smootherstep to interpolate between input and output dimension for hidden dimensions
		# Because the world works in S-Curves!
		hiddenSizes: list[int] = []
		for i in range(hiddenCount):
			t = (i + 1) / (hiddenCount + 1) # 1/3, 2/3 instead of 0/2, 1/2
			interpolator = t*t*t * (t * (t * 6 - 15) + 10) # Smootherstep

			hiddenSizes.append(
				round(
					inputDimension +
					interpolator * (outputDimension - inputDimension)
				)
			)

		"""
		[Ꝟ Create layers Ꝟ]
		"""

		layers: list[nn.Module] = []

		# Input layer
		layers.append(nn.Linear(inputDimension, hiddenSizes[0]))
		layers.append(nn.GELU())

		# Hidden layers
		for i in range(len(hiddenSizes) - 1):
			hiddenInputDimension = hiddenSizes[i]
			hiddenOutputDimension = hiddenSizes[i + 1]
			layers.append(nn.Linear(hiddenInputDimension, hiddenOutputDimension))
			layers.append(nn.GELU())

		# Output layer (no normalisation)
		layers.append(nn.Linear(hiddenSizes[-1], outputDimension))

		self.mlp = nn.Sequential(*layers)
		UseMuon(self.mlp)

	def forward(self, x):
		mlpOutput = self.mlp(x)

		return mlpOutput

class EmbeddingProjectionResidualMLP(nn.Module):
	"""
	Creates an MLP and a Linear residual to translate embeddings across dimensions and embedding spaces.
	Uses a learned mixing factor between the MLP and Linear residual to blend between them as training progresses.

	( [MLP] * alpha )
		↓
	Adds → [ Output ]
		↑
	( [Linear Residual] * (1-alpha) )
	
	"""
	def __init__(
			self,
			inputDimension: int, outputDimension: int, hiddenCount: int | None = None,
			estimatedTotalTrainSteps: int = 10000,
			biasStart: float = -2.0, biasEnd: float = 20.0,
			learnedOffsetWeightDecay: float = 0.995
		):
		"""
		Creates an MLP and Linear residual model.
	
		Args:
			inputDimension (int): The size of the dimension of the input vector
			outputDimension (int): The size of the dimension of the output vector
			hiddenCount (int | None = None): The amount of hidden layers to use, min 1, if None is calculated (NOT SET TO 0)
			estimatedTotalTrainSteps (int = 10000): After how many training steps should the MLP take a majority of the contribution
			biasStart (float = -2.0): Starting bias for the sigmoid blending factor, negative means stronger towards the Residual
			biasEnd (float = 20.0): Finishing bias for the sigmoid blending factor, positive means stronger towards the MLP
			learnedOffsetWeightDecay (float = 0.995): How much to multiply the learned gate offset by every optimiser step, makes it tend towards zero offset and helps ensure that it doesn't force the residual to have a majority of the contribution
			
		Raises:
			ValueError: If any of the dimensions are negative or zero
			ValueError: If estimatedTotalTrainSteps is negative or zero
			ValueError: If hiddenCount set to a number less than 1
		"""
		super().__init__()

		if inputDimension < 1 or outputDimension < 1:
			raise ValueError("Dimensions must be positive")

		if estimatedTotalTrainSteps < 1:
			raise ValueError("estimatedTotalTrainSteps must be positive")


		"""
		[Ꝟ Calculate / find hidden layer count Ꝟ]
		"""

		if hiddenCount is not None:
			hiddenCount = round(hiddenCount)

			if hiddenCount < 1:
				raise ValueError("hiddenCount must be a number greater than or equal to 1")

		else:
			# Get the absolute projection ratio, 4096 → 1024 is treated the same as 1024 → 4096 (4x)
			projectionRatio = inputDimension / outputDimension
			if projectionRatio < 1: projectionRatio = 1 / projectionRatio

			# min{⌈ √1.6x ⌉, 10} rough untested equation to estimate layer count from projection ratio
			hiddenCount = min(math.ceil(1.6 * math.sqrt(projectionRatio)), 10)

		"""
		[Ꝟ Calculate hidden dimension sizes Ꝟ]
		"""

		# Use smootherstep to interpolate between input and output dimension for hidden dimensions
		# Because the world works in S-Curves!
		hiddenSizes: list[int] = []
		for i in range(hiddenCount):
			t = (i + 1) / (hiddenCount + 1) # 1/3, 2/3 instead of 0/2, 1/2
			interpolator = t*t*t * (t * (t * 6 - 15) + 10) # Smootherstep

			hiddenSizes.append(
				round(
					inputDimension +
					interpolator * (outputDimension - inputDimension)
				)
			)

		"""
		[Ꝟ Create layers Ꝟ]
		"""

		layers: list[nn.Module] = []

		# Input layer
		layers.append(nn.Linear(inputDimension, hiddenSizes[0]))
		layers.append(nn.GELU())

		# Hidden layers
		for i in range(len(hiddenSizes) - 1):
			hiddenInputDimension = hiddenSizes[i]
			hiddenOutputDimension = hiddenSizes[i + 1]
			layers.append(nn.Linear(hiddenInputDimension, hiddenOutputDimension))
			layers.append(nn.GELU())

		# Output layer (no normalisation)
		layers.append(nn.Linear(hiddenSizes[-1], outputDimension))

		self.mlp = nn.Sequential(*layers)
		UseMuon(self.mlp)

		self.residual = nn.Linear(inputDimension, outputDimension, bias=False)
		UseMuon(self.residual)

		"""
		[Ꝟ Other Ꝟ]
		"""

		# Learned gate offset, exists to delay the switch from Residual → MLP if it's too quick for the model
		self.gateOffset = nn.Parameter(torch.zeros(1))

		# Train scheduling
		self.learnedOffsetWeightDecay = learnedOffsetWeightDecay
		self.totalSteps = estimatedTotalTrainSteps
		self.biasStart = biasStart
		self.biasEnd = biasEnd
		self.register_buffer("step", torch.tensor(0, dtype=torch.long))

	
	def _CalculateSchedulerBias(self):
		t = torch.clamp(
			self.step.float() / self.totalSteps,
			max=1.0
		)

		return self.biasStart + t * (
			self.biasEnd - self.biasStart
		)

	def advance_scheduler(self):
		self.step.add_(1)

		with torch.no_grad():
			self.gateOffset.mul_(self.learnedOffsetWeightDecay)

	def forward(self, x):
		residualOutput = self.residual(x)
		mlpOutput = self.mlp(x)

		# Alpha is a calculated and learned blending factor between the MLP and Residual, starts at 0 and progresses to 1
		alpha = torch.sigmoid(self.gateOffset + self._CalculateSchedulerBias())

		blendedOutput = (
			alpha * mlpOutput +
			(1 - alpha) * residualOutput
		)
		return blendedOutput