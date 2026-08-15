using System.Diagnostics;
using BeagleLib.Engine.FitFunc;
using BeagleLib.Util;
using BeagleLib.VM;
using ILGPU;
using ILGPU.Algorithms;
using ILGPU.Algorithms.ScanReduceOperations;

namespace BeagleLib.Engine;

public static class MainKernel
{
    #region Kernel
    //Patch K3 decomposition: one block = one organism. Threads stride over experiments in steps of
    //Group.DimX, so the GPU block size is fully decoupled from ExperimentsPerGeneration for BOTH fit
    //modes. A single CodeMachine instance is created per thread and REUSED across its experiments
    //(the VM arrays are hoisted out of the loop; only the pointers/masks reset per call). The script is
    //staged into shared memory once per block (uniform across the block).
    public static void Kernel<TFitFunc>(
        uint numberOfExperiments,
        ArrayView<int> scriptStarts,
        ArrayView<Command> allCommands,
        uint groupStart,
        ArrayView<float> allInputs,
        uint inputsCount,
        ArrayView<float> correctOutputs,

        ArrayView<int> rewards,
        TFitFunc fitFunc,
        byte fastMath,
        ArrayView<int> halfDone,
        int halfSplit)

        where TFitFunc : struct, IFitFunc
    {
        //script start
        var myScriptStart = checked((uint)scriptStarts[(int)Grid.IdxX]);

        //script end and length
        var myScriptEnd = (int)Grid.IdxX >= scriptStarts.Length - 1 ? (int)allCommands.Length : scriptStarts[(int)Grid.IdxX + 1];
        var myScriptLength = checked((uint)(myScriptEnd - (int)myScriptStart));

        //block-uniform script view (global) then staged into shared memory once
        var commands = allCommands.SubView(myScriptStart, myScriptLength);
        var sharedCommands = SharedMemory.Allocate<Command>(BConfig.MaxScriptLength);
        for (var i = (int)Group.IdxX; i < (int)myScriptLength; i += (int)Group.DimX)
        {
            sharedCommands[i] = commands[i];
        }
        Group.Barrier();
        var commandsLocal = sharedCommands.SubView(0, myScriptLength);

        //one VM per thread, reused for all of this thread's experiments
        //Patch N1: per-block shared stack for small blocks (stride 33 avoids bank conflicts on the
        //uniform StackPointer since all lanes execute the same script). Larger blocks fall back to
        //per-thread local arrays.
        var blockSize = (int)Group.DimX;
        var sharedStack = SharedMemory.Allocate<float>(64 * 33);
        var codeMachine = new CodeMachine();
        codeMachine.FastMath = fastMath != 0;
        if (blockSize <= 64)
        {
            codeMachine.UseSharedStack = true;
            codeMachine.SharedStackView = sharedStack.SubView((int)Group.IdxX * 33, BConfig.StackSize);
            codeMachine.InitClipboardArrays();
        }
        else
        {
            codeMachine.InitArrays();
        }

        if (fitFunc.UseCorrelationFit)
        {
            //= covariance-identity sums accumulated per thread over its strided experiments
            float sumX = 0, sumY = 0, sumXX = 0, sumXY = 0, sumYY = 0;
            var countVv = 0;
            var mismatches = 0;
            var invMatches = 0;

            for (var experiment = (uint)Group.IdxX; experiment < numberOfExperiments; experiment += (uint)Group.DimX)
            {
                var inputs = allInputs.SubView(((long)groupStart + experiment) * inputsCount, (long)inputsCount);
                var expOutput = codeMachine.RunCommandsReuse(inputs, commandsLocal);
                var correctOutput = correctOutputs[(long)(groupStart + experiment)];

                var isOutputValid = expOutput.IsValidNumber();
                var isCorrectOutputValid = correctOutput.IsValidNumber();

                if (isOutputValid && isCorrectOutputValid)
                {
                    countVv++;
                    sumX += expOutput;
                    sumY += correctOutput;
                    sumXX += expOutput * expOutput;
                    sumXY += expOutput * correctOutput;
                    sumYY += correctOutput * correctOutput;
                }
                else if (isOutputValid ^ isCorrectOutputValid) mismatches++;
                else invMatches++;
            }

            var countTotal = GroupExtensions.AllReduce<int, AddInt32>(countVv);
            var sumXTotal = GroupExtensions.AllReduce<float, AddFloat>(sumX);
            var sumYTotal = GroupExtensions.AllReduce<float, AddFloat>(sumY);
            var sumXXTotal = GroupExtensions.AllReduce<float, AddFloat>(sumXX);
            var sumXYTotal = GroupExtensions.AllReduce<float, AddFloat>(sumXY);
            var sumYYTotal = GroupExtensions.AllReduce<float, AddFloat>(sumYY);
            var mismatchTotal = GroupExtensions.AllReduce<int, AddInt32>(mismatches);
            var invMatchTotal = GroupExtensions.AllReduce<int, AddInt32>(invMatches);

            if (Group.IsFirstThread)
            {
                int score;
                if (sumXXTotal.IsValidNumber() && sumXYTotal.IsValidNumber() && sumYYTotal.IsValidNumber())
                {
                    float rSquared = 0;
                    if (countTotal != 0)
                    {
                        var invN = 1f / countTotal;
                        var covXY = sumXYTotal - sumXTotal * sumYTotal * invN;
                        var covXX = sumXXTotal - sumXTotal * sumXTotal * invN;
                        var covYY = sumYYTotal - sumYTotal * sumYTotal * invN;
                        var denominator = covXX * covYY;
                        if (denominator != 0) rSquared = covXY * covXY / denominator;
                    }
                    if (rSquared < 0) rSquared = 0;
                    if (rSquared > 1) rSquared = 1;
                    Debug.Assert(rSquared is <= 1 and >= 0);

                    score = (int)(BConfig.MaxScore * (numberOfExperiments - (mismatchTotal + invMatchTotal)) * rSquared * rSquared) - BConfig.MaxScore * (mismatchTotal - invMatchTotal);
                }
                else
                {
                    score = (int)(-BConfig.MaxScore * numberOfExperiments);
                }
                rewards[(int)Grid.IdxX] = score;
            }
        }
        else
        {
            var myScore = 0;
            for (var experiment = (uint)Group.IdxX; experiment < numberOfExperiments; experiment += (uint)Group.DimX)
            {
                var inputs = allInputs.SubView(((long)groupStart + experiment) * inputsCount, (long)inputsCount);
                var expOutput = codeMachine.RunCommandsReuse(inputs, commandsLocal);
                var correctOutput = correctOutputs[(long)(groupStart + experiment)];

                var isOutputValid = expOutput.IsValidNumber();
                var isCorrectOutputValid = correctOutput.IsValidNumber();

                int experimentScore;
                if (isOutputValid && isCorrectOutputValid) experimentScore = fitFunc.FitFunction(expOutput, correctOutput);
                else experimentScore = fitFunc.FitFunctionIfInvalid(isOutputValid, isCorrectOutputValid);
                myScore += experimentScore;
            }

            var total = GroupExtensions.AllReduce<int, AddInt32>(myScore);
            if (Group.IsFirstThread) rewards[(int)Grid.IdxX] = total;
        }

        //Patch M3: publish first-half completion so the host can start early births (single-launch pipeline)
        //Patch M3: signal the host when all first-half blocks (orgs [0, halfSplit)) completed their rewards
        //write, so the CPU can start the first half's births while the rest of the kernel is still running.
        if (halfSplit > 0 && (int)Grid.IdxX < halfSplit && Group.IsFirstThread)
        {
            Atomic.Add(ref halfDone[0], 1);
        }
    }
    #endregion
}
