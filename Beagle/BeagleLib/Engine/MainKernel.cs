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
        byte fastMath)

        where TFitFunc : struct, IFitFunc
    {
        //Figure out the indexes
        var index = Group.IdxX + (long)Grid.IdxX * Group.DimX; //TODO: Grid.LongGlobalIndex.X;
        var organismIdx = index / numberOfExperiments;
        var experimentIdx = index % numberOfExperiments;

        //script start
        var myScriptStart = checked((uint)scriptStarts[organismIdx]);

        //script end and length
        var myScriptEnd = organismIdx >= scriptStarts.Length - 1 ? (int)allCommands.Length : scriptStarts[organismIdx + 1];
        var myScriptLength = checked((uint)(myScriptEnd - myScriptStart));

        //execute commands
        var inputs = allInputs.SubView((uint)((groupStart + experimentIdx) * inputsCount), inputsCount);
        var commands = allCommands.SubView(myScriptStart, myScriptLength);

        //Patch J1: the script is identical for every thread in the block (one block = one organism),
        //so stage it into shared memory once and execute from shared instead of re-fetching every
        //command from global memory in all 512 threads.
        var sharedCommands = SharedMemory.Allocate<Command>(BConfig.MaxScriptLength);
        for (var i = (int)Group.IdxX; i < (int)myScriptLength; i += (int)Group.DimX)
        {
            sharedCommands[i] = commands[i];
        }
        Group.Barrier();
        var commandsLocal = sharedCommands.SubView(0, myScriptLength);

        var codeMachine = new CodeMachine();
        codeMachine.FastMath = fastMath != 0;
        var output = codeMachine.RunCommands(inputs, commandsLocal);

        //get correct output
        var correctOutput = correctOutputs[groupStart + experimentIdx];

        //valid/invalid outputs
        var isOutputValid = output.IsValidNumber();
        var isCorrectOutputValid = correctOutput.IsValidNumber();

        if (fitFunc.UseCorrelationFit)
        {
            //Patch H2: single-round reduction. Using the covariance identity
            //  sum(dx*dy) = sum(x*y) - sum(x)*sum(y)/n,  sum(dx*dx) = sum(x*x) - sum(x)^2/n
            //we only need n, sum(x), sum(y), sum(x*x), sum(x*y), sum(y*y) - all computed in one
            //per-thread pass and reduced in ONE round (no mean broadcast, no second phase).
            //Float accumulators: plenty of precision for fitness; all 7 reductions are independent.
            float sumX = 0, sumY = 0, sumXX = 0, sumXY = 0, sumYY = 0;
            var countVv = 0;
            if (isOutputValid && isCorrectOutputValid)
            {
                countVv = 1;
                sumX = output;
                sumY = correctOutput;
                sumXX = sumX * sumX;
                sumXY = sumX * sumY;
                sumYY = sumY * sumY;
            }

            var mismatches = 0;
            var invMatches = 0;
            if (!(isOutputValid && isCorrectOutputValid))
            {
                //XOR returns true if values are different
                if (isOutputValid ^ isCorrectOutputValid) mismatches = 1;
                else invMatches = 1;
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
                    //covariance identity (all values already reduced across the group)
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

                    //safety guard mirroring the two-pass version
                    if (rSquared < 0) rSquared = 0;
                    if (rSquared > 1) rSquared = 1;
                    Debug.Assert(rSquared is <= 1 and >= 0);

                    //r can range from 0 to 1
                    //punishment is based on the percentage of mismatches, number of experiments cancels out
                    score = (int)(BConfig.MaxScore * (numberOfExperiments - (mismatchTotal + invMatchTotal)) * rSquared * rSquared) - BConfig.MaxScore * (mismatchTotal - invMatchTotal);
                }
                else
                {
                    score = (int)(-BConfig.MaxScore * numberOfExperiments);
                }
                rewards[organismIdx] = score;
            }
        }
        else
        {
            int score;
            //if (isOutputValid && isCorrectOutputValid) score = fitFunc.FitFunction(allInputs, (uint)(groupStart + experimentIdx * inputsCount), inputsCount, output, correctOutput);
            if (isOutputValid && isCorrectOutputValid) score = fitFunc.FitFunction(output, correctOutput);
            else score = fitFunc.FitFunctionIfInvalid(isOutputValid, isCorrectOutputValid);

            //Patch B: one block = one organism (Group.DimX == numberOfExperiments), so
            //replace global atomics with a block reduction: one global write per organism.
            var total = GroupExtensions.AllReduce<int, AddInt32>(score);
            if (Group.IsFirstThread) rewards[organismIdx] = total;
        }
    }
    #endregion
}