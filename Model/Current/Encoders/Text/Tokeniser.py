import unicodedata
from collections import defaultdict
import heapq
import time
import json
import emoji
import random

# EXAMPLE USAGE:


# Train the tokeniser (or can be done using tokeniser.Train())
"""
with open("TokeniserData.txt", "r", encoding = "utf-8") as tokeniserDataFile:
	tokeniser = Tokeniser(text = tokeniserDataFile.read(), targetCount = 2048, filePath = "Model/Encoders/Text/TokeniserData.json")
	print("Done")
"""

# Load from file
"""
tokeniser = Tokeniser()
tokeniser.Load("Model/Encoders/Text/TokeniserData.json")
"""

# Test!
"""
while True:
	tokeniser.Tokenise(input(), debugPrint = True)
"""



SPECIAL_TOKENS: list[str] = [
	"[Ꝟ Header Ꝟ]",
	"[Ꝟ ConversationID Ꝟ]",
	"[Ꝟ Timestamp Ꝟ]",
	"[Ꝟ LatestTimestamp Ꝟ]",
	"[Ꝟ HeaderEnd Ꝟ]",

	"[Ꝟ ResponseID Ꝟ]",
	"[Ꝟ ParentResponseID Ꝟ]",
	"[Ꝟ Sender Ꝟ]",
	"[Ꝟ Channel Ꝟ]",
	"[Ꝟ StartMessage Ꝟ]",
	"[Ꝟ EndMessage Ꝟ]",
	"[Ꝟ EndTurn Ꝟ]",

	"[Ꝟ ToolCall Ꝟ]",

	"[Ꝟ BeginningOfSequence Ꝟ]",
	"[Ꝟ Mask Ꝟ]",
]

PREMADE_TOKENS: list[str] = [
	" ", "  ", "    "
]

# Every digit from 0-999
for i in range(1000):
	PREMADE_TOKENS.append(str(i))

WHITESPACE_GROUPS = {
	" ": [4, 2, 1],
	"	": [1]
}


class Tokeniser:
	def __init__(self, text: str | None = None, targetCount: int | None = None, filePath: str | None = None):
		self.tokenToID: dict[str, int] = {}
		self.IDtoToken: dict[int, str] = {}
		

		if text is not None and targetCount is not None and filePath is not None:
			self.Train(text, targetCount, filePath)

		if text is None and targetCount is None and filePath is not None:
			self.Load(filePath)

		
	def Tokenise(self, text: str, debugPrint: bool = False) -> list[int]:
		tokens: list[int] = []

		maxTokenLength: int = max((len(token) for token in self.tokenToID))

		i = 0
		textLength = len(text)

		while i < textLength:
			best = None
			# Try every possible length
			for j in range(i + 1, i + maxTokenLength + 1):
				token = text[i:j]
				if token in self.tokenToID:
					best = token

			if best is None:
				i += 1
				#raise RuntimeError(f"No token for {text[i:j]!r}")
			else:
				tokens.append(self.tokenToID[best])
				i += len(best)
			

		if debugPrint:
			index = 0
			ansiColours: list[int] = [88, 98, 27, 22, 64, 3, 202]
			for token in tokens:
				print(f"\x1b[48;5;{ansiColours[index%len(ansiColours)]}m\x1b[38;5;231m{self.IDtoToken[token]}\x1b[0m", end = "")
				index+=1
			print()

		return tokens


	def Load(self, filePath: str) -> None:
		with open(filePath, "r", encoding="utf-8") as file:
			data = json.load(file)

		self.tokenToID = {str(token): int(tokenID) for token, tokenID in data["TokenToID"].items()}
		self.IDtoToken = {int(tokenID): str(token) for tokenID,token in data["IDtoToken"].items()}

	def Train(self, text: str, targetCount: int, filePath: str | None = None, debugPrint: bool = False) -> tuple[dict[str, int], dict[int, str]]:
		groups: list[str] = []
		groups.extend(self._PreProcess(text))

		# Populate the starting tokens with every character found in the training data
		tokenIndex = -1
		tokenToID: dict[str, int] = dict()
		IDtoToken: dict[int, str] = dict()
		EXTRA_TOKENS: list[str] = []
		EXTRA_TOKENS.extend(SPECIAL_TOKENS)
		EXTRA_TOKENS.extend(PREMADE_TOKENS)
		for token in EXTRA_TOKENS:
			if tokenToID.get(token) is None:
				tokenIndex += 1
				tokenToID[token] = tokenIndex
				IDtoToken[tokenIndex] = token

		for group in groups:
			for char in group:
				if tokenToID.get(char) is None:
					tokenIndex += 1
					tokenToID[char] = tokenIndex
					IDtoToken[tokenIndex] = char

		# Tokenise the whole list with the special, additional, and base tokens.
		tokenisedGroups: list[list[int]] = []

		print("Groups:", len(groups))
		print("Longest:", max((len(g)) for g in groups), max(groups, key=len))
		print(sorted((len(g) for g in groups), reverse=True)[:20])

		maxTokenLengthStart = max((len(token) for token in tokenToID))

		startTime: float = time.time()
		for group in groups:
			result: list[int] = []
			i = 0
			groupLength = len(group)
			while i < groupLength:
				best = None
				# Try every possible length
				for j in range(i + 1, groupLength + 1):
					if j-i <= maxTokenLengthStart:
						token = group[i:j]
						if token in tokenToID:
							best = token

				if best is None:
					raise RuntimeError(f"No token for {group[i]!r}")

				result.append(tokenToID[best])
				i += len(best)

			tokenisedGroups.append(result)
		print("Initial groups tokenised")

		

		# Pair to number of counts
		pairCounts: dict[tuple[int, int], int] = defaultdict(int)

		# Pair to locations where it occurs
		# (document index, token index)
		pairLocations: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)

		# Build initial pair shtufff
		for docID, group in enumerate(tokenisedGroups):
			for i in range(len(group) - 1):
				pair = (group[i], group[i + 1])

				pairCounts[pair] += 1
				pairLocations[pair].add((docID, i))

		# Max heap
		heap: list[tuple[int, int, int]] = []
		for pair, count in pairCounts.items():
			heapq.heappush(
				heap,
				(-count, pair[0], pair[1])
			)

		def AddPair(pair: tuple[int, int], docID: int, pos: int):
			if pair[0] == pair[1] and False:
				pass
			pairCounts[pair] += 1
			pairLocations[pair].add((docID, pos))
			heapq.heappush(
				heap,
				(-pairCounts[pair], pair[0], pair[1])
			)

		def RemovePair(pair: tuple[int, int], docID: int, pos: int):
			location = (docID, pos)

			if location not in pairLocations[pair]:
				return

			pairLocations[pair].remove(location)
			pairCounts[pair] -= 1

			if pairCounts[pair] < 0:
				raise RuntimeError(f"Negative pair count for {pair}")

		while len(tokenToID) < targetCount:
			# Current highest pair
			while heap:
				negativeCount, a, b = heapq.heappop(heap)
				if pairCounts[(a, b)] == -negativeCount and pairLocations[(a, b)]:
					break
			else:
				break

			# Create token
			tokenIndex += 1
			newToken = IDtoToken[a] + IDtoToken[b]
			if newToken in tokenToID:
				continue

			newID = tokenIndex
			tokenToID[newToken] = newID
			IDtoToken[newID] = newToken

			if debugPrint:
				print(
					f"Merge: {IDtoToken[a]!r} + {IDtoToken[b]!r} "
					f"= {newToken!r} | "
					f"Occurrences: {-negativeCount}"
				)

			# Get all locations before modfying
			locations = sorted(
				pairLocations[(a, b)],
				key=lambda x: (x[0], -x[1])
			)

			for docID, pos in locations:
				group = tokenisedGroups[docID]

				# Position may be invalid after previous merges
				if pos >= len(group)-1:
					continue
				if group[pos] != a or group[pos+1] != b:
					continue

				# Remove affected pairs
				if pos > 0:
					RemovePair(
						(group[pos-1], a),
						docID,
						pos-1
					)
				RemovePair(
					(a, b),
					docID,
					pos
				)
				if pos + 2 < len(group):
					RemovePair(
						(b, group[pos+2]),
						docID,
						pos+1
					)

				# Replace pair
				group[pos] = newID
				del group[pos+1]

				# Add new neighbouring pairs
				if pos > 0:
					AddPair(
						(group[pos-1], newID),
						docID,
						pos-1
					)
				if pos + 1 < len(group):
					AddPair(
						(newID, group[pos+1]),
						docID,
						pos
					)

			# Remove old pair completely
			pairLocations[(a,b)].clear()
			pairCounts[(a,b)] = 0

		endTime: float = time.time()
		print(f"It took: {endTime-startTime} seconds.")

		self.tokenToID = tokenToID
		self.IDtoToken = IDtoToken
		self.maxTokenLength = max((len(token) for token in tokenToID))

		if filePath is not None:
			tokenCounts: dict[int, int] = {}
			totalTokens = 0

			for group in tokenisedGroups:
				totalTokens += len(group)
				for tokenID in group:
					tokenCounts[tokenID] = tokenCounts.get(tokenID, 0) + 1

			extraTokenIDs: set[int] = set()
			for token in EXTRA_TOKENS:
				if token in tokenToID:
					extraTokenIDs.add(tokenToID[token])

			orderedTokens: list[dict[str, str | int | float]] = []

			# First the special + premade tokens
			for token in EXTRA_TOKENS:
				tokenID = tokenToID[token]

				count = tokenCounts.get(tokenID, 0)

				orderedTokens.append({
					"ID": tokenID,
					"Token": token,
					"Mentions": count,
					"DatasetPercentage": ((count / totalTokens * 100)if totalTokens else 0.0)
				})

			# Every token by usage
			remaining = [
				(tokenID, count)
				for tokenID, count in tokenCounts.items()
				if tokenID not in extraTokenIDs
			]

			remaining.sort(key=lambda x: (-x[1], x[0]))

			for tokenID, count in remaining:
				orderedTokens.append({
					"ID": tokenID,
					"Token": IDtoToken[tokenID],
					"Mentions": count,
					"DatasetPercentage": count / totalTokens * 100
				})

			# Learned but USELESS and unused
			unused = [
				tokenID
				for tokenID in IDtoToken
				if tokenID not in tokenCounts
				and tokenID not in extraTokenIDs
			]

			unused.sort()

			for tokenID in unused:
				orderedTokens.append({
					"ID": tokenID,
					"Token": IDtoToken[tokenID],
					"Mentions": 0,
					"DatasetPercentage": 0.0
				})
			with open(filePath, "w", encoding = "utf-8") as file:
				json.dump({
					"Stats": {
						"TokenCount": len(tokenToID),
						"TrainingTime": endTime-startTime,
						"MaxTokenLength": max((len(token) for token in tokenToID)),
						"DatasetTokenCount": totalTokens
					},
					"TokenToID": tokenToID,
					"IDtoToken": IDtoToken,
					"TokenData": orderedTokens},
				file, indent = 4, ensure_ascii=False)

		return (tokenToID, IDtoToken)


	_categoryCache: dict[str, str] = {}

	def _DecideType(self, character: str, previous: str) -> str:
		category: str = self._categoryCache.get(character, "")
		if category == "":
			category: str = unicodedata.category(character)
			self._categoryCache[character] = category

		TEXT_CODES: list[str] = [
			"Lu", "Ll", "Lt", "LC", "Lm", "Lo", "L", # Letters with different cases
			"Mn", "Mc", "Me", "M" # Modifier characters
		]
		NUMBER_CODES = [
			"Nd", "Nl", "No", "N" # Numbers
		]
		PUNCTUATION_CODES = [
			"Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "P", # Punctuation
			"Sm", "Sc", "Sk", "So", "S", # Maths, currency, modifier, other symbols
		]
		WHITESPACE_CODES = [
			"Zs"
		]
		NEWLINE_CODES = [
			"Zl", "Zp", # Line+paragraph separators
			"Cc", "Cf" # Control + format
		]

		if emoji.is_emoji(character):
			return f"emoji{character}{previous}{random.random()}"
		elif category in TEXT_CODES:
			return "text"
		elif category in NUMBER_CODES:
			return "number"
		elif category in PUNCTUATION_CODES:
			return f"punctuation"
		elif category in WHITESPACE_CODES:
			return f"whitespace{character}"
		elif category in NEWLINE_CODES:
			return f"whitespace{character}{previous}"
		else:
			return "other"

	def _PreProcess(self, text: str) -> list[str]:
		"""
		What it must do:
		- Accumulate whitespace
		- Accumulate numbers
		"""
		
			

		groups1: list[tuple[str, str]] = []

		accumulator: list[str] = []
		type: str = ""
		prevType: str = ""

		for i in range(len(text)):
			prevChar = text[i-1] if i > 0 else ""
			char = text[i]

			type = self._DecideType(char, prevChar)

			if type != prevType and prevType != "":
				groups1.append((prevType, "".join(accumulator)))
				accumulator = []

			accumulator.append(char)
			prevType = type
		groups1.append((type, "".join(accumulator)))



		# Fuse spaces with the next word
		groups2: list[tuple[str, str]] = []
		prevGroup: tuple[str, str] = ("", "")
		nextGroup: tuple[str, str] = ("", "")
		for i in range(len(groups1)):
			group = groups1[i]
			if prevGroup == ("", ""):
				prevGroup = group
				groups2.append(group)
				continue

			if i < len(groups1)-1:
				nextGroup = groups1[i+1]
			else:
				nextGroup = ("", "")

			if group[0] == "text" and prevGroup[0] == "whitespace ":
				if len(prevGroup[1]) == 1:
					groups2.append((group[0], " "+group[1]))
					prevGroup = group
					continue
				groups2.append((prevGroup[0], prevGroup[1][:-1]))
				groups2.append((group[0], " "+group[1]))
				prevGroup = group
				continue

			if group[0] == "whitespace " and nextGroup[0] == "text":
				prevGroup = group
				continue

			groups2.append(group)
			prevGroup = group

		# Chunk numbers into blocks of 3 (from the end)
		# Split whitespace into correct chunks
		# Separate all punctuations
		groups3: list[str] = []
		for group in groups2:
			if "whitespace" in group[0]:
				if WHITESPACE_GROUPS.get(group[1][0]) == None:
					# If its not got a set amount of sizes it can have then do individually
					for char in group[1]:
						groups3.append(char)
					continue
				sizes: list[int] | None = WHITESPACE_GROUPS.get(group[1][0])
				currentLen: int = 0
				if sizes is not None:
					currentLen = len(group[1])
					for size in sizes:
						for i in range(currentLen // size):
							groups3.append(group[1][0]*size)
						currentLen = currentLen % size
				continue

			if group[0] == "number":
				count: int = len(group[1]) // 3
				if len(group[1])%3 != 0:
					groups3.append(group[1][:len(group[1])%3])
					for i in range(count):
						groups3.append(group[1][i*3+len(group[1])%3:i*3+3+len(group[1])%3])
					continue
				for i in range(count):
					groups3.append(group[1][i*3:i*3+3])
				continue

			groups3.append(group[1])
						
		return groups3
