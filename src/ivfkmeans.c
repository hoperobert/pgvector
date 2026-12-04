#include "postgres.h"

#include <float.h>
#include <math.h>

#include "access/genam.h"
#include "fmgr.h"
#include "ivfflat.h"
#include "miscadmin.h"
#include "utils/float.h"		/* for M_PI with MSVC */
#include "utils/memutils.h"
#include "utils/relcache.h"

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

/*
 * e-means: mini-batch k-means with an exponential moving average of each
 * cluster's sum and count, a cosine-decayed step and dead cluster revival.
 *
 * e-means: outperforming k-means (in one-tenth the epochs)
 * https://arxiv.org/abs/2611.09501
 *
 * Batch size and initial step follow the paper's scaling laws (Table 2),
 * which were fit with n/k >= 8.
 */
#define EMEANS_EPOCHS			3
#define EMEANS_INITIAL_COUNT	1e-10	/* initial centers carry almost no weight */
#define EMEANS_FINAL_STEP		0.1		/* step decays to this fraction of its start */
#define EMEANS_REVIVE_INTERVAL	5		/* batches between dead cluster checks */
#define EMEANS_REVIVE_THRESHOLD 0.1		/* dead below this fraction of mean count */
#define EMEANS_SPLIT_DELTA		(1.0f / 128)	/* bfloat16 machine epsilon */

typedef struct EmeansState
{
	FmgrInfo   *procinfo;
	FmgrInfo   *normprocinfo;
	Oid			collation;
	const IvfflatTypeInfo *typeInfo;
	int			dimensions;
	int			numCenters;
	VectorArray samples;
	VectorArray centers;		/* c_j = S_j / N_j, in the index type */
	float	   *sums;			/* S_j: moving average of batch sums */
	double	   *counts;			/* N_j: moving average of batch counts */
	int		   *groupCounts;	/* n_j: points assigned in the current group */
	int		   *groupStarts;	/* where each center's points start in grouped */
	int		   *grouped;		/* sample indices ordered by center */
	float	   *groupSum;		/* s_j for one center */
	float	   *scratch;
	Pointer		candidate;
	MemoryContext tmpCtx;		/* for normalizing and distances */
}			EmeansState;

/*
 * Batch size B = 0.035 k^0.13 n^0.88 T^0.81, as a power of two (Eq. 7)
 */
static int
EmeansBatchSize(int numSamples, int numCenters, int epochs)
{
	double		size = 0.035 * pow(numCenters, 0.13) * pow(numSamples, 0.88) * pow(epochs, 0.81);

	/* The paper uses a smaller batch for larger datasets */
	if (numSamples > 2000000)
		size /= 8;

	if (size <= 1)
		return 1;

	return Min(1 << (int) rint(log2(size)), numSamples);
}

/*
 * Initial step alpha0 = min(0.824 k^-0.46 B^0.90 n^-0.45 T^-0.11, 1) (Eq. 6)
 */
static double
EmeansInitialStep(int numSamples, int numCenters, int batchSize, int epochs)
{
	double		step = 0.824 * pow(numCenters, -0.46) * pow(batchSize, 0.90) * pow(numSamples, -0.45) * pow(epochs, -0.11);

	return Min(step, 1.0);
}

/*
 * Cosine schedule from alpha0 down to EMEANS_FINAL_STEP * alpha0 (Eq. 5)
 */
static double
EmeansStep(double initialStep, int batch, int totalBatches)
{
	double		cosine = 0.5 * (1 + cos(M_PI * batch / totalBatches));

	return initialStep * (EMEANS_FINAL_STEP + (1 - EMEANS_FINAL_STEP) * cosine);
}

static inline float *
CenterSum(EmeansState * state, int center)
{
	return state->sums + (Size) center * state->dimensions;
}

/*
 * Write S_j / N_j to the center, keeping the previous center
 * if it cannot be normalized
 */
static void
SetCenter(EmeansState * state, int center)
{
	float	   *sum = CenterSum(state, center);
	double		count = state->counts[center];
	Datum		value = PointerGetDatum(state->candidate);

	for (int i = 0; i < state->dimensions; i++)
	{
		float		x = sum[i] / count;

		if (isinf(x))
			x = x > 0 ? FLT_MAX : -FLT_MAX;

		state->scratch[i] = x;
	}

	state->typeInfo->updateCenter(state->candidate, state->dimensions, state->scratch);

	if (state->normprocinfo != NULL)
	{
		MemoryContext oldCtx;

		if (!IvfflatCheckNorm(state->normprocinfo, state->collation, value))
			return;

		oldCtx = MemoryContextSwitchTo(state->tmpCtx);
		value = IvfflatNormValue(state->typeInfo, state->collation, value);
		MemoryContextSwitchTo(oldCtx);
	}

	VectorArraySet(state->centers, center, DatumGetPointer(value));

	if (state->normprocinfo != NULL)
		MemoryContextReset(state->tmpCtx);
}

/*
 * Find the closest center
 */
static int
ClosestCenter(EmeansState * state, Datum sample)
{
	double		minDistance = DBL_MAX;
	int			closestCenter = 0;

	/* Distances are allocated where float8 is not pass-by-value */
	MemoryContext oldCtx = MemoryContextSwitchTo(state->tmpCtx);

	for (int j = 0; j < state->numCenters; j++)
	{
		double		distance = DatumGetFloat8(FunctionCall2Coll(state->procinfo, state->collation, sample, PointerGetDatum(VectorArrayGet(state->centers, j))));

		if (distance < minDistance)
		{
			minDistance = distance;
			closestCenter = j;
		}
	}

	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(state->tmpCtx);

	return closestCenter;
}

/*
 * Shuffle with Fisher-Yates
 */
static void
Shuffle(int *order, int length)
{
	for (int i = length - 1; i > 0; i--)
	{
		int			j = pg_prng_uint32(&pg_global_prng_state) % (i + 1);
		int			tmp = order[i];

		order[i] = order[j];
		order[j] = tmp;
	}
}

/*
 * Start from distinct random samples with negligible weight
 */
static void
InitCenters(EmeansState * state, int *order)
{
	int			numSamples = state->samples->length;

	Shuffle(order, numSamples);

	for (int j = 0; j < state->numCenters; j++)
	{
		float	   *sum = CenterSum(state, j);
		Pointer		sample = VectorArrayGet(state->samples, order[j % numSamples]);

		VectorArrayAdd(state->centers, sample);

		memset(sum, 0, sizeof(float) * state->dimensions);
		state->typeInfo->sumCenter(sample, state->dimensions, sum);
		for (int i = 0; i < state->dimensions; i++)
			sum[i] *= EMEANS_INITIAL_COUNT;

		state->counts[j] = EMEANS_INITIAL_COUNT;
	}
}

/*
 * Pick a donor center with probability proportional to its count
 */
static int
PickDonor(EmeansState * state, double totalCount)
{
	double		choice = totalCount * pg_prng_double(&pg_global_prng_state);
	int			j;

	for (j = 0; j < state->numCenters - 1; j++)
	{
		choice -= state->counts[j];
		if (choice <= 0)
			break;
	}

	return j;
}

/*
 * Split a donor in two to replace each dead center, as Faiss does
 */
static void
ReviveDeadCenters(EmeansState * state)
{
	double		totalCount = 0;
	double		threshold;

	for (int j = 0; j < state->numCenters; j++)
		totalCount += state->counts[j];

	threshold = EMEANS_REVIVE_THRESHOLD * totalCount / state->numCenters;

	for (int j = 0; j < state->numCenters; j++)
	{
		int			donor;
		float	   *deadSum;
		float	   *donorSum;
		double		count;

		if (state->counts[j] >= threshold)
			continue;

		donor = PickDonor(state, totalCount);
		if (donor == j)
			continue;

		deadSum = CenterSum(state, j);
		donorSum = CenterSum(state, donor);

		/* Halve the donor and nudge the halves apart */
		for (int i = 0; i < state->dimensions; i++)
		{
			float		delta = (i % 2 == 0 ? EMEANS_SPLIT_DELTA : -EMEANS_SPLIT_DELTA) * donorSum[i] / 2;

			deadSum[i] = donorSum[i] / 2 + delta;
			donorSum[i] = donorSum[i] / 2 - delta;
		}

		totalCount -= state->counts[j];
		count = state->counts[donor] / 2;
		state->counts[j] = count;
		state->counts[donor] = count;

		SetCenter(state, j);
		SetCenter(state, donor);
	}
}

/*
 * Order samples by assigned center with a counting sort, so each center's
 * points can be summed with a single vector of scratch space
 */
static void
GroupByCenter(EmeansState * state, const int *indices, int length, const int *assignments)
{
	int			start = 0;

	memset(state->groupCounts, 0, sizeof(int) * state->numCenters);

	for (int b = 0; b < length; b++)
		state->groupCounts[assignments[indices[b]]]++;

	for (int j = 0; j < state->numCenters; j++)
	{
		state->groupStarts[j] = start;
		start += state->groupCounts[j];
	}

	for (int b = 0; b < length; b++)
		state->grouped[state->groupStarts[assignments[indices[b]]]++] = indices[b];

	/* Filling moved each start to the next center's, so shift back */
	for (int j = 0; j < state->numCenters; j++)
		state->groupStarts[j] -= state->groupCounts[j];
}

/*
 * Sum the points grouped under a center
 */
static float *
GroupSum(EmeansState * state, int center)
{
	const int  *members = state->grouped + state->groupStarts[center];

	memset(state->groupSum, 0, sizeof(float) * state->dimensions);

	for (int m = 0; m < state->groupCounts[center]; m++)
		state->typeInfo->sumCenter(VectorArrayGet(state->samples, members[m]), state->dimensions, state->groupSum);

	return state->groupSum;
}

/*
 * Assign a batch and fold it into the moving averages (Eq. 2)
 */
static void
UpdateBatch(EmeansState * state, const int *batch, int batchSize, double step, int *assignments)
{
	for (int b = 0; b < batchSize; b++)
	{
		int			i = batch[b];

		/* Can take a while, so ensure we can interrupt */
		CHECK_FOR_INTERRUPTS();

		assignments[i] = ClosestCenter(state, PointerGetDatum(VectorArrayGet(state->samples, i)));
	}

	GroupByCenter(state, batch, batchSize, assignments);

	for (int j = 0; j < state->numCenters; j++)
	{
		float	   *sum = CenterSum(state, j);

		state->counts[j] = (1 - step) * state->counts[j] + step * state->groupCounts[j];

		for (int i = 0; i < state->dimensions; i++)
			sum[i] *= 1 - step;

		/* Centers without points keep their position since S_j and N_j decay together */
		if (state->groupCounts[j] > 0)
		{
			float	   *groupSum = GroupSum(state, j);

			for (int i = 0; i < state->dimensions; i++)
				sum[i] += step * groupSum[i];

			SetCenter(state, j);
		}
	}
}

/*
 * Replace each center with the mean of the points assigned to it
 * in the last epoch, which can only lower the loss
 */
static void
FinalizeCenters(EmeansState * state, const int *order, const int *assignments)
{
	GroupByCenter(state, order, state->samples->length, assignments);

	for (int j = 0; j < state->numCenters; j++)
	{
		if (state->groupCounts[j] == 0)
			continue;

		memcpy(CenterSum(state, j), GroupSum(state, j), sizeof(float) * state->dimensions);
		state->counts[j] = state->groupCounts[j];
		SetCenter(state, j);
	}
}

/*
 * Run e-means on the samples
 */
static void
Emeans(Relation index, VectorArray samples, VectorArray centers, int dimensions, const IvfflatTypeInfo * typeInfo, Size memoryUsed)
{
	EmeansState state;
	int			numCenters = centers->maxlen;
	int			numSamples = samples->length;
	int			batchSize = EmeansBatchSize(numSamples, numCenters, EMEANS_EPOCHS);
	int			batchesPerEpoch = (numSamples + batchSize - 1) / batchSize;
	int			totalBatches = EMEANS_EPOCHS * batchesPerEpoch;
	double		initialStep = EmeansInitialStep(numSamples, numCenters, batchSize, EMEANS_EPOCHS);
	int		   *order;
	int		   *assignments;
	int			batch = 0;

	/* Calculate allocation sizes */
	Size		sumsSize = mul_size(sizeof(float), mul_size(numCenters, dimensions));
	Size		countsSize = mul_size(sizeof(double), numCenters);
	Size		centerIndexSize = mul_size(sizeof(int), numCenters);
	Size		samplesIndexSize = mul_size(sizeof(int), numSamples);
	Size		totalSize = memoryUsed;

	totalSize = add_size(totalSize, sumsSize);
	totalSize = add_size(totalSize, countsSize);
	totalSize = add_size(totalSize, mul_size(2, centerIndexSize));
	totalSize = add_size(totalSize, mul_size(3, samplesIndexSize));

	/* Check memory requirements */
	IvfflatCheckMemoryUsage(totalSize);

	state.procinfo = index_getprocinfo(index, 1, IVFFLAT_KMEANS_DISTANCE_PROC);
	state.normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_KMEANS_NORM_PROC);
	state.collation = index->rd_indcollation[0];
	state.typeInfo = typeInfo;
	state.dimensions = dimensions;
	state.numCenters = numCenters;
	state.samples = samples;
	state.centers = centers;
	state.sums = palloc_extended(sumsSize, MCXT_ALLOC_HUGE);
	state.counts = palloc(countsSize);
	state.groupCounts = palloc(centerIndexSize);
	state.groupStarts = palloc(centerIndexSize);
	state.grouped = palloc(samplesIndexSize);
	state.groupSum = palloc_array_checked(float, dimensions);
	state.scratch = palloc_array_checked(float, dimensions);
	/* Zero so padding written to the index is initialized */
	state.candidate = palloc0(centers->itemsize);
	state.tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
										 "Ivfflat e-means temporary context",
										 ALLOCSET_DEFAULT_SIZES);

	order = palloc(samplesIndexSize);
	assignments = palloc(samplesIndexSize);
	for (int i = 0; i < numSamples; i++)
		order[i] = i;

	InitCenters(&state, order);

	for (int epoch = 0; epoch < EMEANS_EPOCHS; epoch++)
	{
		Shuffle(order, numSamples);

		/* Split the epoch into batches of near-equal size */
		for (int b = 0; b < batchesPerEpoch; b++)
		{
			int			start = (int) ((int64) b * numSamples / batchesPerEpoch);
			int			end = (int) ((int64) (b + 1) * numSamples / batchesPerEpoch);

			UpdateBatch(&state, order + start, end - start, EmeansStep(initialStep, batch, totalBatches), assignments);

			if (++batch % EMEANS_REVIVE_INTERVAL == 0)
				ReviveDeadCenters(&state);
		}
	}

	FinalizeCenters(&state, order, assignments);
}

/*
 * Quick approach if we have no data
 */
static void
RandomCenters(Relation index, VectorArray centers, int dimensions, const IvfflatTypeInfo * typeInfo)
{
	FmgrInfo   *normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_KMEANS_NORM_PROC);
	Oid			collation = index->rd_indcollation[0];
	float	   *x = palloc_array_checked(float, dimensions);

	/* Fill with random data */
	while (centers->length < centers->maxlen)
	{
		Pointer		center = VectorArrayGet(centers, centers->length++);

		for (int i = 0; i < dimensions; i++)
			x[i] = (float) pg_prng_double(&pg_global_prng_state);

		typeInfo->updateCenter(center, dimensions, x);
	}

	if (normprocinfo != NULL)
	{
		MemoryContext normCtx = AllocSetContextCreate(CurrentMemoryContext,
													  "Ivfflat norm temporary context",
													  ALLOCSET_DEFAULT_SIZES);

		IvfflatNormVectors(typeInfo, collation, centers, dimensions, normCtx);
		MemoryContextDelete(normCtx);
	}
}

/*
 * Ensure no NaN or infinite values
 */
static void
CheckElements(VectorArray centers, int dimensions, const IvfflatTypeInfo * typeInfo)
{
	float	   *scratch = palloc_array_checked(float, dimensions);

	for (int i = 0; i < centers->length; i++)
	{
		for (int j = 0; j < dimensions; j++)
			scratch[j] = 0;

		/* /fp:fast may not propagate NaN with MSVC, but that's alright */
		typeInfo->sumCenter(VectorArrayGet(centers, i), dimensions, scratch);

		for (int j = 0; j < dimensions; j++)
		{
			if (isnan(scratch[j]))
				elog(ERROR, "NaN detected. Please report a bug.");

			if (isinf(scratch[j]))
				elog(ERROR, "Infinite value detected. Please report a bug.");
		}
	}
}

/*
 * Ensure no zero vectors for cosine distance
 */
static void
CheckNorms(VectorArray centers, Relation index)
{
	/* Check NORM_PROC instead of KMEANS_NORM_PROC */
	FmgrInfo   *normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_NORM_PROC);
	Oid			collation = index->rd_indcollation[0];

	if (normprocinfo == NULL)
		return;

	for (int i = 0; i < centers->length; i++)
	{
		if (!IvfflatCheckNorm(normprocinfo, collation, PointerGetDatum(VectorArrayGet(centers, i))))
			elog(ERROR, "Zero norm detected. Please report a bug.");
	}
}

/*
 * Detect issues with centers
 */
static void
CheckCenters(Relation index, VectorArray centers, int dimensions, const IvfflatTypeInfo * typeInfo)
{
	if (centers->length != centers->maxlen)
		elog(ERROR, "Not enough centers. Please report a bug.");

	CheckElements(centers, dimensions, typeInfo);
	CheckNorms(centers, index);
}

/*
 * Compute centers with e-means
 * We use spherical centers for inner product and cosine
 */
void
IvfflatKmeans(Relation index, VectorArray samples, VectorArray centers, int dimensions, const IvfflatTypeInfo * typeInfo, Size memoryUsed)
{
	MemoryContext kmeansCtx = AllocSetContextCreate(CurrentMemoryContext,
													"Ivfflat kmeans temporary context",
													ALLOCSET_DEFAULT_SIZES);
	MemoryContext oldCtx = MemoryContextSwitchTo(kmeansCtx);

	if (samples->length == 0)
		RandomCenters(index, centers, dimensions, typeInfo);
	else
		Emeans(index, samples, centers, dimensions, typeInfo, memoryUsed);

	CheckCenters(index, centers, dimensions, typeInfo);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(kmeansCtx);
}
