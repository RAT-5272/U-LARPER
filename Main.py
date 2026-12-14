"""
Temporary test file to validate the encoder works (it did)
"""



import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from Model.Current.Helpers.EncoderDecoderTransformer import EncoderDecoderTransformer
from Model.Current.Encoders.Text.Tokeniser import Tokeniser

import time



TOKENISER_PATH = "ModelSave/TokeniserData.json"
MODEL_PATH = "ModelSave/TransformerCheckpoint.pt"


TOKEN_COUNT = 4096

INPUT_SEQUENCE_LENGTH = 768
OUTPUT_SEQUENCE_LENGTH = 768

EMBEDDING_DIMENSION = 384
FEED_FORWARDS_DIMENSION = 1152

ENCODER_COUNT = 3
DECODER_COUNT = 2

ATTENTION_HEAD_COUNT = 8

DROPOUT = 0.1


BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 3e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
# Train tokeniser
with open("TokeniserData.txt", "r", encoding = "utf-8") as tokeniserDataFile:
    tokeniser = Tokeniser(text = tokeniserDataFile.read(), targetCount = TOKEN_COUNT, filePath = TOKENISER_PATH)
    print("Done")
"""

tokeniser = Tokeniser(filePath = TOKENISER_PATH)
print("Loaded Tokeniser")

PAD_TOKEN = tokeniser.tokenToID["[Ꝟ Mask Ꝟ]"]
BOS_TOKEN = tokeniser.tokenToID["[Ꝟ StartMessage Ꝟ]"]
EOS_TOKEN = tokeniser.tokenToID["[Ꝟ EndMessage Ꝟ]"]


import json
import torch
from concurrent.futures import ThreadPoolExecutor

PRETRAINING_CHUNK_SIZE_CHARACTERS = 2048
TOKENISER_BATCH_SIZE = 512
NUM_WORKERS = 12


def _TokenisePair(pair):
    sourceText, targetText = pair

    sourceTokens = tokeniser.Tokenise(sourceText)
    targetTokens = tokeniser.Tokenise(targetText)

    return sourceTokens, targetTokens


def _EncodePair(pair):
    sourceTokens, targetTokens = pair

    # Leave room for special tokens
    sourceTokens = sourceTokens[:INPUT_SEQUENCE_LENGTH - 1]
    targetTokens = targetTokens[:OUTPUT_SEQUENCE_LENGTH - 2]

    sourceTokens.append(EOS_TOKEN)
    targetTokens = [BOS_TOKEN] + targetTokens + [EOS_TOKEN]

    return (
        torch.tensor(sourceTokens, dtype=torch.long),
        torch.tensor(targetTokens, dtype=torch.long)
    )


def CreateDataset():
    trainingData = []

    pretrainingDataTokenCount = 0
    sftTokenCount = 0

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:

        # PRETRAINING
        print("Processing pretraining data...")

        with open("TrainingData/PretrainingData.txt", encoding="utf-8") as file:

            previousChunk = file.read(PRETRAINING_CHUNK_SIZE_CHARACTERS)

            while True:
                batch = []

                for _ in range(TOKENISER_BATCH_SIZE):
                    currentChunk = file.read(PRETRAINING_CHUNK_SIZE_CHARACTERS)

                    if not currentChunk:
                        break

                    batch.append((previousChunk, currentChunk))
                    previousChunk = currentChunk

                if not batch:
                    break

                tokenisedBatch = executor.map(_TokenisePair, batch)

                for sourceTokens, targetTokens in tokenisedBatch:
                    pretrainingDataTokenCount += len(targetTokens)

                    trainingData.append(_EncodePair((sourceTokens, targetTokens)))

        # SFT
        print("Processing SFT data...")

        with open("TrainingData/SFT.jsonl", encoding="utf-8") as file:

            batch = []

            def ProcessSFTBatch(batch):
                nonlocal sftTokenCount

                tokenisedBatch = executor.map(_TokenisePair, batch)

                for sourceTokens, targetTokens in tokenisedBatch:
                    sftTokenCount += len(targetTokens)

                    trainingData.append(_EncodePair((sourceTokens, targetTokens)))

            for line in file:
                data = json.loads(line)

                messages = data.get("messages", [])

                if len(messages) < 2:
                    continue

                batch.append((
                    messages[0]["content"],
                    messages[1]["content"]
                ))

                if len(batch) >= BATCH_SIZE:
                    ProcessSFTBatch(batch)
                    batch = []

            if batch:
                ProcessSFTBatch(batch)

    print(f"Pretraining tokens: {pretrainingDataTokenCount}")
    print(f"SFT tokens: {sftTokenCount}")
    print(f"Total training examples: {len(trainingData)}")

    return trainingData





class InstructionDataset(Dataset):
    def __init__(self):
        self.data = CreateDataset()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

def CollateBatch(batch):
    sources, targets = zip(*batch)

    sources = pad_sequence(
        sources,
        batch_first=True,
        padding_value=PAD_TOKEN
    )

    targets = pad_sequence(
        targets,
        batch_first=True,
        padding_value=PAD_TOKEN
    )

    return sources, targets


model = EncoderDecoderTransformer(
    sourceVocabularySize = TOKEN_COUNT,
    targetVocabularySize = TOKEN_COUNT,

    sourceSequenceLength = INPUT_SEQUENCE_LENGTH,
    targetSequenceLength = OUTPUT_SEQUENCE_LENGTH,

    embeddingDimension = EMBEDDING_DIMENSION,

    encoderBlockCount = ENCODER_COUNT,
    decoderBlockCount = DECODER_COUNT,

    attentionHeadCount = ATTENTION_HEAD_COUNT,

    feedForwardsDimension = FEED_FORWARDS_DIMENSION,

    dropout = DROPOUT
)

model.to(device)

total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total: {total}, Trainable: {trainable}")




dataset = InstructionDataset()

dataloader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=CollateBatch
)



optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


lossFunction = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)



trainStartTime = time.time()

for epoch in range(EPOCHS):
    model.train()

    totalLoss = 0

    for batchIndex, (source, target) in enumerate(dataloader):

        source = source.to(device)
        target = target.to(device)

        # Shift targets right for teacher forcing
        decoderInput = target[:, :-1]
        expectedOutput = target[:, 1:]

        # Source padding mask
        sourceMask = (source != PAD_TOKEN)[:, None, None, :]

        # Target padding + causal mask
        targetLength = decoderInput.shape[1]

        causalMask = torch.tril(
            torch.ones(
                targetLength,
                targetLength,
                device=device
            )
        ).bool()

        targetMask = (
            (decoderInput != PAD_TOKEN)[:, None, None, :]
            & causalMask[None, None, :, :]
        )

        # Forward pass
        encoderOutput = model.Encode(source, sourceMask)

        decoderOutput = model.Decode(
            encoderOutput,
            sourceMask,
            decoderInput,
            targetMask
        )

        logits = model.Project(decoderOutput)

        # Calculate loss
        loss = lossFunction(
            logits.reshape(-1, TOKEN_COUNT),
            expectedOutput.reshape(-1)
        )

        # Backpropagation
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        totalLoss += loss.item()

        percentageComplete = (epoch * len(dataloader) + batchIndex) / (len(dataloader) * EPOCHS)

        if batchIndex % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batchIndex}/{len(dataloader)} | "
                f"Loss: {loss.item():.4f}\n"
                f"Time elapsed: {time.time()-trainStartTime:.1f} | Estimated time left: {(1/percentageComplete) * (time.time() - trainStartTime):.1f}\n"
            )

    averageLoss = totalLoss / len(dataloader)

    percentageComplete = (epoch * len(dataloader) + batchIndex) / (len(dataloader) * EPOCHS)

    print(
        f"\nEpoch {epoch + 1} complete\n"
        f"Average Loss: {averageLoss:.4f}\n"
        f"Time elapsed: {time.time()-trainStartTime:.1f} | Estimated time left: {(1/percentageComplete) * (time.time() - trainStartTime):.1f}\n"
    )

    torch.save(model.state_dict(), "TransformerCheckpoint.pt")








def Detokenise(tokenIDs):
    tokens = [tokeniser.IDtoToken[tokenID] for tokenID in tokenIDs]

    # Support either string-based or byte-based tokenisers
    if tokens and isinstance(tokens[0], bytes):
        return b"".join(tokens).decode("utf-8", errors="replace")

    return "".join(tokens)


def GenerateResponse(prompt: str, maxNewTokens=OUTPUT_SEQUENCE_LENGTH - 1):
    model.eval()

    # Tokenise the user's prompt
    sourceTokens = tokeniser.Tokenise(prompt)

    sourceTokens = sourceTokens[:INPUT_SEQUENCE_LENGTH - 1]
    sourceTokens.append(EOS_TOKEN)

    source = torch.tensor(
        [sourceTokens],
        dtype=torch.long,
        device=device
    )

    sourceMask = (source != PAD_TOKEN)[:, None, None, :]

    generatedTokens = [BOS_TOKEN]

    with torch.no_grad():

        # Encode the prompt only once
        encoderOutput = model.Encode(source, sourceMask)

        for _ in range(maxNewTokens):

            decoderInput = torch.tensor(
                [generatedTokens],
                dtype=torch.long,
                device=device
            )

            targetLength = decoderInput.shape[1]

            # Causal attention mask
            causalMask = torch.tril(
                torch.ones(
                    targetLength,
                    targetLength,
                    device=device
                )
            ).bool()

            targetMask = (
                (decoderInput != PAD_TOKEN)[:, None, None, :]
                & causalMask[None, None, :, :]
            )

            # Predict next token
            decoderOutput = model.Decode(
                encoderOutput,
                sourceMask,
                decoderInput,
                targetMask
            )

            logits = model.Project(decoderOutput)

            nextTokenScores = logits[0, -1].clone()

            # Prevent generating padding or another BOS token
            nextTokenScores[PAD_TOKEN] = float("-inf")
            nextTokenScores[BOS_TOKEN] = float("-inf")

            nextToken = nextTokenScores.argmax().item()

            if nextToken == EOS_TOKEN:
                break

            generatedTokens.append(nextToken)

    return Detokenise(generatedTokens[1:])


while True:
    print(GenerateResponse(input("You: ")))