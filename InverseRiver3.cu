#include <fstream>
#include <curand_kernel.h>

// coded by Jormun 20260805

#define N0 100
#define N1 50
#define N2 50
#define P 3
#define T 10000
#define S (80600 - 2) / 7

struct cubit
{
    cubit *idx[P][P][P];
    int flg = 0;
    float f[3][P][P][P];
    float w[P][P][P] = {1. / 216., 1. / 54., 1. / 216., 1. / 54., 2. / 27., 1. / 54., 1. / 216., 1. / 54., 1. / 216.,
                        1. / 54., 2. / 27., 1. / 54., 2. / 27., 8. / 27., 2. / 27., 1. / 54., 2. / 27., 1. / 54.,
                        1. / 216., 1. / 54., 1. / 216., 1. / 54., 2. / 27., 1. / 54., 1. / 216., 1. / 54., 1. / 216.};
    float rho, ux, uy, uz, eddy, tau = 0.53;
};

struct block
{
    cubit cbt[N0][N1][N2];

    void csview(int interval)
    {
        static int timing = -1;
        ++timing;
        if (timing % interval)
            return;
        std::string file, title = "x,y,z,u,v,w,f,eddy";
        if (timing > 99999)
            file = "view_99999.csv";
        else if (timing > 9999)
            file = "view_" + std::to_string(timing) + ".csv";
        else if (timing > 999)
            file = "view_0" + std::to_string(timing) + ".csv";
        else if (timing > 99)
            file = "view_00" + std::to_string(timing) + ".csv";
        else if (timing > 9)
            file = "view_000" + std::to_string(timing) + ".csv";
        else
            file = "view_0000" + std::to_string(timing) + ".csv";
        std::ofstream pen(file, std::ios::out | std::ios::trunc);
        pen << title << std::endl;
        for (int n2 = 0; n2 < N2; ++n2)
            for (int n1 = 0; n1 < N1; ++n1)
                for (int n0 = 0; n0 < N0; ++n0)
                    pen << n0 << ',' << n1 << ',' << n2 << ',' << cbt[n0][n1][n2].ux << ',' << cbt[n0][n1][n2].uy << ',' << cbt[n0][n1][n2].uz
                        << ',' << cbt[n0][n1][n2].flg << ',' << cbt[n0][n1][n2].eddy << std::endl;
    }
};

struct inverse
{
    float value[S][12], center[S][6];

    inverse(std::string file, float a = 10.0, float bx = 10.0, float by = 10.0, float bz = 10)
    {
        std::string trash;
        std::ifstream glasses(file + ".stl", std::ios::in);
        glasses >> trash >> trash;
        for (int s = 0; s < S; ++s)
            glasses >> trash >> trash >> value[s][0] >> value[s][1] >> value[s][2] >>
                trash >> trash >>
                trash >> value[s][3] >> value[s][4] >> value[s][5] >>
                trash >> value[s][6] >> value[s][7] >> value[s][8] >>
                trash >> value[s][9] >> value[s][10] >> value[s][11] >>
                trash >>
                trash;
        glasses >> trash >> trash;
        glasses.close();

        float pos[12];
        std::ofstream pen(file + "-t.stl", std::ios::out | std::ios::trunc);
        pen << "solid exported" << std::endl;
        for (int s = 0; s < S; ++s)
        {
            pos[0] = value[s][0], pos[1] = value[s][1], pos[2] = value[s][2],
            pos[3] = a * value[s][3] + bx, pos[4] = a * value[s][4] + by, pos[5] = a * value[s][5] + bz,
            pos[6] = a * value[s][6] + bx, pos[7] = a * value[s][7] + by, pos[8] = a * value[s][8] + bz,
            pos[9] = a * value[s][9] + bx, pos[10] = a * value[s][10] + by, pos[11] = a * value[s][11] + bz;

            center[s][0] = pos[0], center[s][1] = pos[1], center[s][2] = pos[2],
            center[s][3] = (pos[3] + pos[6] + pos[9]) / 3.0,
            center[s][4] = (pos[4] + pos[7] + pos[10]) / 3.0,
            center[s][5] = (pos[5] + pos[8] + pos[11]) / 3.0;

            pen << "\tfacet normal " << pos[0] << ' ' << pos[1] << ' ' << pos[2] << std::endl;
            pen << "\t\touter loop" << std::endl;
            pen << "\t\t\tvertex " << pos[3] << ' ' << pos[4] << ' ' << pos[5] << std::endl;
            pen << "\t\t\tvertex " << pos[6] << ' ' << pos[7] << ' ' << pos[8] << std::endl;
            pen << "\t\t\tvertex " << pos[9] << ' ' << pos[10] << ' ' << pos[11] << std::endl;
            pen << "\t\tendloop" << std::endl;
            pen << "\tendfacet" << std::endl;
        }
        pen << "endsolid exported" << std::endl;
        pen.close();
    }
};

__global__ void slime(block *blk, inverse *ivs)
{
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
    {
        int t;
        float x = blockIdx.x, y = blockIdx.y, z = blockIdx.z, xs, ys, zs, d, ds = 1e9;
        for (int s = 0; s < S; ++s)
        {
            xs = ivs->center[s][3], ys = ivs->center[s][4], zs = ivs->center[s][5];
            d = (x - xs) * (x - xs) + (y - ys) * (y - ys) + (z - zs) * (z - zs);
            if (d < ds)
                ds = d, t = s;
        }
        // d = (x - ivs->center[t][3]) * ivs->center[t][0] + (y - ivs->center[t][4]) * ivs->center[t][1] + (z - ivs->center[t][5]) * ivs->center[t][2];
        d = (x - ivs->center[t][3]) * (x - ivs->center[t][3]) + (y - ivs->center[t][4]) * (y - ivs->center[t][4]) + (z - ivs->center[t][5]) * (z - ivs->center[t][5]);
        if (d < 2)
            blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].flg = 1;
    }
}

__global__ void construct(block *blk)
{
    cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z];
    curandState state;
    curand_init(blockIdx.x, blockIdx.y, 0, &state);
    cbt.f[0][threadIdx.x][threadIdx.y][threadIdx.z] = 1.0 + 0.01 * curand_uniform(&state);
    if (threadIdx.x == 2 && threadIdx.y == 1 && threadIdx.z == 1)
        cbt.f[0][threadIdx.x][threadIdx.y][threadIdx.z] = 5;

    int n0 = blockIdx.x + threadIdx.x - 1, n1 = blockIdx.y + threadIdx.y - 1, n2 = blockIdx.z + threadIdx.z - 1;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        n0 = 0; // n0 = N0 - 1;
    if (blockIdx.x == N0 - 1 && threadIdx.x == P - 1)
        n0 = N0 - 1; // n0 = 0;
    if (blockIdx.y == 0 && threadIdx.y == 0)
        n1 = N1 - 1;
    if (blockIdx.y == N1 - 1 && threadIdx.y == P - 1)
        n1 = 0;
    if (blockIdx.z == 0 && threadIdx.z == 0)
        n2 = N2 - 1;
    if (blockIdx.z == N2 - 1 && threadIdx.z == P - 1)
        n2 = 0;
    cbt.idx[threadIdx.x][threadIdx.y][threadIdx.z] = &(blk->cbt[n0][n1][n2]);

    //     int x = 25, y = 25, z = 25, r = 5;
    //     if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
    //         if ((blockIdx.x - x) * (blockIdx.x - x) + (blockIdx.y - y) * (blockIdx.y - y) + (blockIdx.z - z) * (blockIdx.z - z) < r * r)
    //             cbt.flg = 1;
}

__global__ void roll(block *blk)
{
    blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].f[1][threadIdx.x][threadIdx.y][threadIdx.z] =
        blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].idx[2 - threadIdx.x][2 - threadIdx.y][2 - threadIdx.z]->f[0][threadIdx.x][threadIdx.y][threadIdx.z];
}

__global__ void turn(block *blk)
{
    if (blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].flg == 1)
    {
        cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z];
        cbt.f[1][threadIdx.x][threadIdx.y][threadIdx.z] = cbt.f[0][2 - threadIdx.x][2 - threadIdx.y][2 - threadIdx.z];
        cbt.ux = 0.0, cbt.uy = 0.0, cbt.uz = 0.0;
    }
}

__global__ void back(block *blk)
{
    blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].f[0][threadIdx.x][threadIdx.y][threadIdx.z] = blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z].f[1][threadIdx.x][threadIdx.y][threadIdx.z];
}

__global__ void flows(block *blk)
{
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
    {
        cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z];
        cbt.rho = 0.0, cbt.ux = 0.0, cbt.uy = 0.0, cbt.uz = 0.0;
        for (int j2 = 0; j2 < P; ++j2)
            for (int j1 = 0; j1 < P; ++j1)
                for (int j0 = 0; j0 < P; ++j0)
                    cbt.rho += cbt.f[0][j0][j1][j2];
        for (int i = 0; i < P; ++i)
            for (int j = 0; j < P; ++j)
                cbt.ux += cbt.f[0][2][i][j] - cbt.f[0][0][i][j], cbt.uy += cbt.f[0][i][2][j] - cbt.f[0][i][0][j], cbt.uz += cbt.f[0][i][j][2] - cbt.f[0][i][j][0];
        cbt.ux /= cbt.rho, cbt.uy /= cbt.rho, cbt.uz /= cbt.rho;
    }
}

__global__ void crash(block *blk)
{
    cubit &cbt = blk->cbt[blockIdx.x][blockIdx.y][blockIdx.z];
    cbt.f[2][threadIdx.x][threadIdx.y][threadIdx.z] =
        cbt.rho * cbt.w[threadIdx.x][threadIdx.y][threadIdx.z] *
        (1.0 + 3.0 * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy + (threadIdx.z - 1.0) * cbt.uz) +
         4.5 * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy + (threadIdx.z - 1.0) * cbt.uz) * ((threadIdx.x - 1.0) * cbt.ux + (threadIdx.y - 1.0) * cbt.uy + (threadIdx.z - 1.0) * cbt.uz) -
         1.5 * (cbt.ux * cbt.ux + cbt.uy * cbt.uy + cbt.uz * cbt.uz));
    cbt.f[0][threadIdx.x][threadIdx.y][threadIdx.z] = cbt.f[0][threadIdx.x][threadIdx.y][threadIdx.z] - (1.0 / cbt.tau) * (cbt.f[0][threadIdx.x][threadIdx.y][threadIdx.z] - cbt.f[2][threadIdx.x][threadIdx.y][threadIdx.z]);
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
    {
        float wx = cbt.idx[1][2][1]->uz - cbt.idx[1][1][1]->uz - cbt.idx[1][1][2]->uy + cbt.idx[1][1][1]->uy,
              wy = cbt.idx[1][1][2]->ux - cbt.idx[1][1][1]->ux - cbt.idx[2][1][1]->uz + cbt.idx[1][1][1]->uz,
              wz = cbt.idx[2][1][1]->uy - cbt.idx[1][1][1]->uy - cbt.idx[1][2][1]->ux + cbt.idx[1][1][1]->ux;
        cbt.eddy = sqrt(wx * wx + wy * wy + wz * wz);
    }
}

int main()
{
    inverse *ivs_h = new inverse("doge", 30, 50, 25, 25), *ivs_d;                                                  //
    cudaMalloc((void **)&ivs_d, sizeof(*ivs_h)), cudaMemcpy(ivs_d, ivs_h, sizeof(*ivs_h), cudaMemcpyHostToDevice); //
    dim3 B(N0, N1, N2), G(P, P, P);
    block *blk_h = new block(), *blk_d;
    cudaMalloc((void **)&blk_d, sizeof(*blk_h)), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
    construct<<<B, G>>>(blk_d), slime<<<B, G>>>(blk_d, ivs_d), cudaDeviceSynchronize();

    for (int t = 0; t <= T; ++t)
    {
        roll<<<B, G>>>(blk_d), back<<<B, G>>>(blk_d), flows<<<B, G>>>(blk_d);
        turn<<<B, G>>>(blk_d), back<<<B, G>>>(blk_d), crash<<<B, G>>>(blk_d);
        cudaMemcpy(blk_h, blk_d, sizeof(*blk_d), cudaMemcpyDeviceToHost), blk_h->csview(1000), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
    }
    // cudaMemcpy(blk_h, blk_d, sizeof(*blk_d), cudaMemcpyDeviceToHost), blk_h->csview(1), cudaMemcpy(blk_d, blk_h, sizeof(*blk_h), cudaMemcpyHostToDevice);
}