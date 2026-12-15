from ..Model.Current import ULARPER


"""
Rough structure of tests that I want, not actually how it will be
"""

"""

# Use python unittest library?

overfittingData = [
    (
        "[7+F.R:XEdAB0NtH/S5Zt5:Bpc$;7EX0",
        "W}yk_b]az3_@M[+)47tT)Xw?*?,=a,p:"
    ),
    (
        "wBP4wpt*4NmV?!X8Jg6N;Eka$,[pqx08",
        "jpJ@u9e(rfKB(#!e:?,rTwXyZx(/$1z%" 
    ),
    (
        "9Z3(FC6gPp65w3YDVz&M(JH3M=hF3c09",
        "UXAjkMp9)[yj0Yn,/Vn(-Z)$5/YR$Gx{" 
    )
]


model = ULARPER.ULARPER(
    # Config
)

# Train individual parts
trainingLog = model.textEncoder.Train(overfittingData, config=config)


# NOTE: This can also be used to test the final proper encoder and what sort of embeddings it creates, if they are close to current token IDs or not
allExactMatches = True
for data in overfittingData:
    modelTokensOutput = model.textEncoder.Encode(data[0], returnTokenIDs = True)
    detokenisedResponse = model.textTokeniser.Detokenise(modelOutputs)

    if detokenisedResponse != data[1]:
        allExactMatches = False

if allExactMatches:
    pass
    
"""