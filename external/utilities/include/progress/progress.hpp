#ifndef UTIL_PROGRESS_HPP
#define UTIL_PROGRESS_HPP
#include <iostream>

namespace progress{

	class progress{
	public:
		double task = 1.;
		double finished = 0.;
		int barWidth = 60;

		void show(const std::string & info){
			double progress = finished / task;
			std::cout << "[";
			int pos = barWidth * (progress + 0.0001);
			for (int i = 0; i < barWidth; ++i) 
				if( i < pos)
					std::cout << "#";
				else
					std::cout << " ";
			std::cout << std::format( "] {:3}%", int(progress * 100.0)) << info << "\r";
			std::cout.flush();
		}

		void finish(){
			std::cout << "\n";
		}
	};

}

#endif
