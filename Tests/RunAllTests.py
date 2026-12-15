import unittest
import EncoderTests

class TextEncoderTests(unittest.TestCase):
    def EncoderOverfitTest(self):
        self.assertEqual(2 + 2, 4)
        print("Addition test passed")

allTests = [
    TextEncoderTests
]

allTestResults = {key: None for key in allTests}

testRunner = unittest.TextTestRunner(verbosity=0)

for test in allTestResults:
    testSuite = (
        unittest.TestLoader()
        .loadTestsFromTestCase(TextEncoderTests)
    )
    
    results = testRunner.run(testSuite)
    allTestResults[test] = results
    print(f"Tests ran: {results.testsRun}")