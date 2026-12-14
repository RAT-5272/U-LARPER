from pathlib import Path


class TextTokeniser:
	def __init__(self,
			loadFromFile: bool | None = None,
			loadPath: Path | None = None,
		):
		"""
		Initialises a TextTokeniser object.

		Args:
			loadPath (Path | None = None): The path to load the tokeniser from, if None then starts as an empty tokeniser.
		"""

		if loadFromFile and loadPath is None:
			raise ValueError("If loadFromFile is True, loadPath must be specified.")

		self.frozen = loadFromFile



	def Freeze(self) -> None: self.frozen = True
	def Unfreeze(self) -> None: self.frozen = False
	
	def Load(self,
			loadPath: Path
		):
		if self.frozen:
			raise AttributeError("TextTokeniser is frozen but a self.Load was attempted which would overwrite data.")
		

	def Train(self,
			saveDirectory: Path,
			saveDebugFile: bool = False
		):
		if self.frozen:
			raise AttributeError("TextTokeniser is frozen but a self.Train was attempted which would overwrite data.")




# EXAMPLE FOR GOOD COMMENTING
def DivideNumbers(a: float, b: float) -> float:
	"""
	Divides one number by another.

	Args:
		a (float): The numerator.
		b (float): The denominator.

	Returns:
		float: The result of the division.

	Raises:
		ZeroDivisionError: If b is zero.
	"""

	return a / b