#ifndef __TIPSY_H__
#define __TIPSY_H__

#include <string>

using namespace std;

#define MAXDIM 3

typedef float Real;

struct gas_particle
{
    Real mass;
    Real pos[MAXDIM];
    Real vel[MAXDIM];
    Real rho;
    Real temp;
    Real hsmooth;
    Real metals;
    Real phi;
};

// struct gas_particle *gas_particles;

struct dark_particle
{
    Real mass;
    Real pos[MAXDIM];
    Real vel[MAXDIM];
    Real eps;
    int  phi;
};

// struct dark_particle *dark_particles;

struct star_particle
{
    Real mass;
    Real pos[MAXDIM];
    Real vel[MAXDIM];
    Real metals;
    Real tform;
    Real eps;
    int  phi;
};

// struct star_particle *star_particles;

struct dump
{
    double time;
    int    nbodies;
    int    ndim;
    int    nsph;
    int    ndark;
    int    nstar;
};

typedef struct dump header;

template <typename real4>
void read_tipsy_file(vector<real4>     &bodyPositions,
                     vector<real4>     &bodyVelocities,
                     vector<int>       &bodiesIDs,
                     const std::string &fileName,
                     int               &NTotal,
                     int               &NFirst,
                     int               &NSecond,
                     int               &NThird)
{
    /*
       Read in our custom version of the tipsy file format written by
       Jeroen Bedorf.  Most important change is that we store particle id on the
       location where previously the potential was stored.
    */

    char fullFileName[256];
    sprintf(fullFileName, "%s", fileName.c_str());

    cout << "Trying to read file: " << fullFileName << endl;

    ifstream inputFile(fullFileName, ios::in | ios::binary);

    if (!inputFile.is_open()) {
        cout << "Can't open input file \n";
        exit(EXIT_SUCCESS);
    }

    dump h;
    inputFile.read((char *)&h, sizeof(h));

    int   idummy;
    real4 positions;
    real4 velocity;


    // Read tipsy header
    // 此读取器用头中的数量字段区分粒子。下方循环只有 dark 和 star 两种读取分支，
    // 使用其他数据文件时先核对布局，尤其要注意 h.nsph 虽被记录，却没有单独的读取分支。
    NTotal  = h.nbodies;
    NFirst  = h.ndark;
    NSecond = h.nstar;
    NThird  = h.nsph;

    // Start reading
    int particleCount = 0;

    dark_particle d;
    star_particle s;

    for (int i = 0; i < NTotal; i++) {
        if (i < NFirst) {
            inputFile.read((char *)&d, sizeof(d));
            // 文件中质量和三维坐标是不同字段，装入后位置的 w 存质量，速度的 w 存 eps。
            // 算相互作用时用的是源位置的 w，全局软化系数另从设备常量取得。
            velocity.w  = d.eps;
            positions.w = d.mass;
            positions.x = d.pos[0];
            positions.y = d.pos[1];
            positions.z = d.pos[2];
            velocity.x  = d.vel[0];
            velocity.y  = d.vel[1];
            velocity.z  = d.vel[2];
            idummy      = d.phi;
        }
        else {
            inputFile.read((char *)&s, sizeof(s));
            velocity.w  = s.eps;
            positions.w = s.mass;
            positions.x = s.pos[0];
            positions.y = s.pos[1];
            positions.z = s.pos[2];
            velocity.x  = s.vel[0];
            velocity.y  = s.vel[1];
            velocity.z  = s.vel[2];
            idummy      = s.phi;
        }

        bodyPositions.push_back(positions);
        bodyVelocities.push_back(velocity);
        bodiesIDs.push_back(idummy);

        particleCount++;
    } // end for

    // round up to a multiple of 256 bodies since our kernel only supports that...
    int newTotal = NTotal;

    // 这条加载路径固定按 256 补齐。若 1000 个粒子，则追加 24 个质量为 0 的位置。
    // 调用者另选计算块大小时，仍需检查新总量是否能被新的块大小整除。
    if (NTotal % 256) {
        newTotal = ((NTotal / 256) + 1) * 256;
    }

    for (int i = NTotal; i < newTotal; i++) {
        positions.w = positions.x = positions.y = positions.z = 0;
        velocity.x = velocity.y = velocity.z = 0;
        bodyPositions.push_back(positions);
        bodyVelocities.push_back(velocity);
        bodiesIDs.push_back(i);
        NFirst++;
    }

    NTotal = newTotal;

    inputFile.close();

    cerr << "Read " << NTotal << " bodies" << endl;
}

#endif //__TIPSY_H__
