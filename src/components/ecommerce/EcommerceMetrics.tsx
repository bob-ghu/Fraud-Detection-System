"use client";
import React from "react";
import Badge from "../ui/badge/Badge";
import { AlertIcon, ArrowDownIcon, ArrowUpIcon, ListIcon, PaperPlaneIcon } from "@/icons";

export const EcommerceMetrics = () => {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-4 md:gap-6">
      {/* <!-- Metric Item Start --> */}
      <div className="rounded-2xl border flex items-end justify-between mt-5 border-gray-200 bg-white p-5 dark:border-gray-800 dark:bg-white/[0.03] md:p-6">
        <div className="flex items-end justify-between gap-6">
          <div className="flex items-center justify-center w-17 h-17 bg-gray-100 rounded-xl dark:bg-gray-800">
            <ListIcon className="text-gray-800 size-6 dark:text-white/90" />
          </div>
          <div>
            <span className="text-sm text-gray-500 dark:text-gray-400">
              Flagged Transactions
            </span>
            <h4 className="mt-2 font-bold text-gray-800 text-title-sm dark:text-white/90">
              754
            </h4>
          </div>
        </div>
        <Badge color="success">
          <ArrowUpIcon />
          10%
        </Badge>
      </div>
      {/* <!-- Metric Item End --> */}

      {/* <!-- Metric Item Start --> */}
      <div className="rounded-2xl border flex items-end justify-between mt-5 border-gray-200 bg-white p-5 dark:border-gray-800 dark:bg-white/[0.03] md:p-6">
        
        <div>
          <span className="text-sm text-gray-500 dark:text-gray-400">
            Balance at Risk
          </span>
          <h4 className="mt-2 font-bold text-gray-800 text-title-sm dark:text-white/90">
            RM1,508,000
          </h4>
        </div>

        <Badge color="success">
          <ArrowDownIcon />
          9.05%
        </Badge>
      </div>
      {/* <!-- Metric Item End --> */}

      {/* <!-- Metric Item Start --> */}
      <div className="rounded-2xl border flex items-end justify-between mt-5 border-gray-200 bg-white p-5 dark:border-gray-800 dark:bg-white/[0.03] md:p-6">
        <div className="flex items-end justify-between gap-6">
          <div className="flex items-center justify-center w-17 h-17 bg-gray-100 rounded-xl dark:bg-gray-800">
            <AlertIcon className="text-gray-800 dark:text-white/90" />
          </div>
          <div>
            <span className="text-sm text-gray-500 dark:text-gray-400">
              Compromised Cards
            </span>
            <h4 className="mt-2 font-bold text-gray-800 text-title-sm dark:text-white/90">
              128
            </h4>
          </div>
        </div>

        <Badge color="error">
          <ArrowUpIcon className="text-error-500" />
          6.08%
        </Badge>
      </div>
      {/* <!-- Metric Item End --> */}

      {/* <!-- Metric Item Start --> */}
      <div className="rounded-2xl border flex items-end justify-between mt-5 border-gray-200 bg-white p-5 dark:border-gray-800 dark:bg-white/[0.03] md:p-6">
        <div className="flex items-end justify-between gap-6">
          <div className="flex items-center justify-center w-17 h-17 bg-gray-100 rounded-xl dark:bg-gray-800">
            <PaperPlaneIcon className="text-gray-800 dark:text-white/90" />
          </div>
          <div>
            <span className="text-sm text-gray-500 dark:text-gray-400">
              Pending Review
            </span>
            <h4 className="mt-2 font-bold text-gray-800 text-title-sm dark:text-white/90">
              184
            </h4>
          </div>
        </div>

        <Badge color="error">
          <ArrowUpIcon className="text-error-500" />
          1.09%
        </Badge>
      </div>
      {/* <!-- Metric Item End --> */}
    </div>
  );
};
